# messages.py
import struct

class SerialMessagePacker:
    """
    工业级二进制控制指令打包器
    协议格式：定长 6 字节二进制帧
    [0xAA][CMD][dx][dy][theta][CHECKSUM]
    """
    def __init__(self, header=0xAA):
        self.header = header

    def pack(self, cmd_id: int, dx: int, dy: int, theta: float) -> bytes:
        # 截断与类型保护（防止越界报错）
        clamped_dx = max(-128, min(127, int(dx)))
        clamped_dy = max(-128, min(127, int(dy)))
        clamped_theta = max(-128, min(127, int(round(theta))))
        
        # 核心打包契约：大端序(>)，2个无符号字节(BB) + 3个有符号字节(bbb)
        payload_format = ">BBbbb"
        pre_pack = struct.pack(payload_format, self.header, cmd_id, clamped_dx, clamped_dy, clamped_theta)
        
        # 低8位累加和校验
        checksum = sum(pre_pack) & 0xFF
        return pre_pack + struct.pack(">B", checksum)

    def send_stm8(self, packet: bytes):
        """
        预留硬件接口：当 STM8 开发板到货后，在此引入 pyserial 并真正发送数据
        """
        print(f"📡 [模拟通信下发STM8] HEX数据包: {packet.hex().upper()}")