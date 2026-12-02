"""通信契约。当前仅保留课堂资料中的6字节示例帧，未经双方确认不得接真机。"""
import struct
from dataclasses import dataclass

HEADER = 0xAA
CMD_VISION_RESULT = 0x01
CMD_HEARTBEAT = 0x00

@dataclass(frozen=True)
class VisionPacket:
    dx: int = 0
    dy: int = 0
    theta: int = 0


class PacketCodec:
    """[AA][CMD][dx:int8][dy:int8][theta:int8][SUM]，SUM为前5字节低8位累加和。
    参数越界时钳位到int8范围，不抛异常。"""
    def pack(self, cmd: int, packet: VisionPacket) -> bytes:
        cmd = max(0, min(255, cmd))
        dx = max(-128, min(127, packet.dx))
        dy = max(-128, min(127, packet.dy))
        theta = max(-128, min(127, packet.theta))
        body = struct.pack(">BBbbb", HEADER, cmd, dx, dy, theta)
        return body + bytes([sum(body) & 0xFF])

    @staticmethod
    def valid(frame: bytes) -> bool:
        return len(frame) == 6 and frame[0] == HEADER and (sum(frame[:5]) & 0xFF) == frame[5]