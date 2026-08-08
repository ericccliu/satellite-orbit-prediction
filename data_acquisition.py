"""
数据获取模块
包含Celestrak客户端和TLE解析器
"""

import asyncio
import aiohttp
import logging
from typing import Dict, List, Optional
from tenacity import retry, retry_if_exception_type, stop_after_attempt
from config import logger, config


class TLEFetchError(RuntimeError):
    """A Celestrak response could not be used for this request."""


class TransientTLEFetchError(TLEFetchError):
    """A retryable transport or upstream-response failure."""


def _client_retry_wait(retry_state) -> float:
    """Use the client's wait setting so mocked retries do not sleep in tests."""
    return float(retry_state.args[0].retry_wait_seconds)


class CelestrakClient:
    """改进的Celestrak客户端"""
    BASE_URL = "https://celestrak.org/NORAD/elements/gp.php"
    
    # 针对大型星座的超时配置
    TIMEOUT_CONFIG = {
        'starlink': 120,      # Starlink 6000+ 颗卫星，需要更长超时
        'oneweb': 60,         # OneWeb ~600 颗卫星
        'iridium-NEXT': 30,   # Iridium 100+ 颗卫星
        'default': 30,        # 其他组默认30秒
    }
    
    def __init__(self, timeout: int = 30, retry_wait_seconds: float = 10.0):
        self.default_timeout = timeout
        if retry_wait_seconds < 0:
            raise ValueError("retry_wait_seconds must be non-negative")
        self.retry_wait_seconds = float(retry_wait_seconds)
    
    def _get_timeout(self, group: str) -> int:
        """根据星座组获取合适的超时时间"""
        return self.TIMEOUT_CONFIG.get(group.lower(), self.default_timeout)
    
    async def fetch_tle_by_group(
        self, 
        group: str, 
        max_satellites: Optional[int] = None,
        use_backup: bool = True
    ) -> Optional[str]:
        """
        从 Celestrak 获取 TLE 数据。

        Transient failures (timeouts, connection errors, HTTP 408/429/5xx, and
        malformed successful responses) are attempted three times per request.
        The public API returns ``None`` after exhaustion so callers have one
        consistent failure result; non-retryable HTTP responses also return
        ``None``. Starlink may additionally make one limited fallback request.
        
        Args:
            group: 卫星组名（如 'starlink'）
            max_satellites: 限制获取的卫星数量（用于大型星座）
            use_backup: 主请求失败后是否启用 Starlink 的限制数量回退请求
            
        Returns:
            TLE文本数据或None
        """
        try:
            return await self._fetch_tle_with_retry(group, max_satellites)
        except TransientTLEFetchError as exc:
            if use_backup and group.lower() == 'starlink' and max_satellites != 2000:
                logger.info("主请求已重试失败；尝试 Starlink 备用限制（前 2000 颗）")
                try:
                    return await self._fetch_tle_with_retry(group, 2000)
                except TLEFetchError as backup_exc:
                    logger.error("Starlink 备用请求失败: %s", backup_exc)
                    return None
            logger.error("获取 %s 组 TLE 数据在重试后失败: %s", group, exc)
            return None
        except TLEFetchError as exc:
            logger.error("获取 %s 组 TLE 数据失败: %s", group, exc)
            return None

    @retry(
        stop=stop_after_attempt(3),
        wait=_client_retry_wait,
        retry=retry_if_exception_type(TransientTLEFetchError),
        reraise=True,
    )
    async def _fetch_tle_with_retry(
        self,
        group: str,
        max_satellites: Optional[int],
    ) -> str:
        """Fetch one group once; tenacity retries only explicit transient failures."""
        timeout = self._get_timeout(group)
        url = f"{self.BASE_URL}?GROUP={group}&FORMAT=tle"
        logger.info(f"获取 {group} 组 TLE 数据 (超时: {timeout}s, 限制: {max_satellites or '无'})")

        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=timeout, connect=10)
            ) as session:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        message = f"Celestrak 返回 HTTP {resp.status}（组: {group}）"
                        if resp.status in {408, 425, 429} or 500 <= resp.status <= 599:
                            raise TransientTLEFetchError(message)
                        raise TLEFetchError(message)
                    tle_text = await resp.text()
        except asyncio.TimeoutError as exc:
            raise TransientTLEFetchError(
                f"获取 {group} 组 TLE 数据超时（{timeout}s）"
            ) from exc
        except aiohttp.ClientError as exc:
            raise TransientTLEFetchError(f"获取 {group} 组 TLE 数据的网络错误: {exc}") from exc

        if max_satellites and max_satellites > 0:
            tle_text = self._limit_satellites(tle_text, max_satellites)

        if not self._validate_tle_response(tle_text):
            raise TransientTLEFetchError(f"{group} 组 TLE 响应未通过格式或 NORAD ID 验证")

        sat_count = len([line for line in tle_text.splitlines() if line.strip().startswith('1 ')])
        logger.info(f"✅ 成功获取 {group} 组 TLE 数据 ({sat_count} 颗卫星)")
        return tle_text
    
    def _limit_satellites(self, tle_text: str, max_count: int) -> str:
        """限制TLE数据中的卫星数量"""
        lines = tle_text.strip().split('\n')
        result_lines = []
        sat_count = 0
        i = 0
        
        while i < len(lines) and sat_count < max_count:
            line = lines[i].strip()
            
            # 卫星名称行
            if line and not (line.startswith('1 ') or line.startswith('2 ')):
                # 检查后续是否有完整的TLE对
                if (i + 2 < len(lines) and 
                    lines[i+1].strip().startswith('1 ') and 
                    lines[i+2].strip().startswith('2 ')):
                    result_lines.extend([line, lines[i+1].strip(), lines[i+2].strip()])
                    sat_count += 1
                    i += 3
                else:
                    i += 1
            else:
                i += 1
        
        logger.info(f"截断到前 {sat_count} 颗卫星")
        return '\n'.join(result_lines)
    
    def _validate_tle_response(self, tle_text: str) -> bool:
        """验证响应至少含一组校验和与 NORAD ID 都正确的 TLE。"""
        if not tle_text or not tle_text.strip():
            return False

        return bool(TLEParser.parse_tle_string(tle_text))

class TLEParser:
    """TLE数据解析器"""
    
    @staticmethod
    def validate_tle_line(line: str) -> bool:
        """验证TLE行格式"""
        if not line or not isinstance(line, str):
            return False
            
        line = line.strip()
        if not line:
            return False
            
        # 名称行（不以1或2开头）
        if not (line.startswith('1 ') or line.startswith('2 ')):
            return True
        
        try:
            # 验证校验和
            if len(line) < 69:
                return False

            norad_id = line[2:7]
            if not norad_id.isdigit():
                return False
                
            checksum = int(line[-1])
            computed = sum(
                int(c) if c.isdigit() else (1 if c == '-' else 0) 
                for c in line[:-1]
            ) % 10
            
            return checksum == computed
        except (ValueError, IndexError):
            return False

    @staticmethod
    def _norad_id(line: str) -> Optional[str]:
        """Return the five-character NORAD catalogue ID from a validated TLE line."""
        norad_id = line[2:7]
        return norad_id if norad_id.isdigit() else None

    @staticmethod
    def _unique_name(base_name: str, norad_id: str, existing: Dict[str, List[str]]) -> str:
        """Preserve same-name satellites instead of silently replacing an entry."""
        if base_name not in existing:
            return base_name

        candidate = f"{base_name} [{norad_id}]"
        suffix = 2
        while candidate in existing:
            candidate = f"{base_name} [{norad_id}] #{suffix}"
            suffix += 1
        logger.warning("重复卫星名称 %r；使用唯一键 %r", base_name, candidate)
        return candidate
    
    @classmethod
    def parse_tle_string(cls, tle_str: str) -> Dict[str, List[str]]:
        """
        解析TLE字符串
        
        Args:
            tle_str: TLE文本字符串
            
        Returns:
            卫星名称到TLE行的映射字典
        """
        if not tle_str or not isinstance(tle_str, str):
            logger.error("无效的TLE输入")
            return {}
        
        lines = [line.strip() for line in tle_str.strip().splitlines() if line.strip()]
        tle_data: Dict[str, List[str]] = {}
        seen_norad_ids = set()
        i = 0
        
        while i < len(lines):
            line = lines[i]
            if line.startswith('1 ') and i + 1 < len(lines) and lines[i + 1].startswith('2 '):
                line1 = line
                line2 = lines[i + 1]
                if not (cls.validate_tle_line(line1) and cls.validate_tle_line(line2)):
                    logger.warning("跳过校验和或格式无效的 TLE 行对（索引 %s）", i)
                    i += 2
                    continue

                line1_norad_id = cls._norad_id(line1)
                line2_norad_id = cls._norad_id(line2)
                if line1_norad_id != line2_norad_id:
                    logger.warning(
                        "跳过 NORAD ID 不一致的 TLE 行对: line1=%s, line2=%s",
                        line1_norad_id,
                        line2_norad_id,
                    )
                    i += 2
                    continue

                norad_id = line1_norad_id
                if norad_id in seen_norad_ids:
                    logger.warning("跳过重复 NORAD ID 的 TLE 行对: %s", norad_id)
                    i += 2
                    continue
                seen_norad_ids.add(norad_id)

                line1 = lines[i]
                line2 = lines[i + 1]
                if i > 0 and not (lines[i - 1].startswith('1 ') or lines[i - 1].startswith('2 ')):
                    name = lines[i - 1].strip()
                else:
                    name = f"SAT_{norad_id}"

                tle_data[cls._unique_name(name, norad_id, tle_data)] = [line1, line2]
                i += 2
            else:
                i += 1
        
        if not tle_data:
            logger.error("未找到有效的TLE数据集")
        else:
            logger.info(f"从输入字符串解析出{len(tle_data)}个有效TLE数据集")
        
        return tle_data
