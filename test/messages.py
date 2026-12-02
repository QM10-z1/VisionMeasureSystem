import struct
import time
import threading

# 指令字(8421 编码,组合直接按位或)
CMD_HEARTBEAT   = 0x00   # 心跳:证明"我活着"
CMD_TRIGGER     = 0x01   # 激发:翻转/冲压动作
CMD_MOTOR_FWD   = 0x02   # 丝杠滑台正向
CMD_MOTOR_REV   = 0x04   # 丝杠滑台反向
CMD_MOTOR_STOP  = 0x08   # 滑台停止
CMD_FLIP        = 0x10   # 翻转机构
CMD_PRESS       = 0x20   # 冲压机构
CMD_ROTATE      = 0x40   # 旋转气缸


class SerialMessagePacker:
    """把待发送信息打包成定长二进制比特流。打包类必须写在 .py 里。"""

    def __init__(self, header=0xAA):
        self.header = header

    def pack(self, cmd_id, dx=0, dy=0, theta=0.0):
        # 参数钳位(clamp):非法输入不报错,收敛到 -128~127 有效行程内
        dx  = max(-128, min(127, int(dx)))
        dy  = max(-128, min(127, int(dy)))
        th  = max(-128, min(127, int(round(theta))))
        # ">" 显式指定大端序;大写 B=无符号,小写 b=有符号(自动补码)
        pre = struct.pack(">BBbbb", self.header, cmd_id, dx, dy, th)
        checksum = sum(pre) & 0xFF          # 前 5 字节累加和,截断为 1 字节
        return pre + struct.pack(">B", checksum)

    @staticmethod
    def parse(data):
        """接收端:先校验,再处理数据。校验 != 纠错,错包丢弃靠发送方超时重发。"""
        if len(data) < 6 or data[0] != 0xAA:
            return None
        if (sum(data[:5]) & 0xFF) != data[5]:
            return None
        cmd = data[1]
        dx, dy, th = struct.unpack(">bbb", data[2:5])
        return {"cmd": cmd, "dx": dx, "dy": dy, "theta": th}


class SerialLink:
    """串口封装 + 接收线程 + 双向心跳检测。"""
    def __init__(self, port, baud):
        self.port, self.baud = port, baud
        self.ser = None
        self.simulated = False
        self._last_hb_send = 0.0
        self._last_hb_recv = 0.0   # 新增：收到下位机应答时间
        self._timeout = 1.5        # 1.5s没收到应答就判定离线
        self._recv_thread = None
        self._running = False
        self.packer = SerialMessagePacker()

    def connect(self):
        try:
            import serial
            self.ser = serial.Serial(self.port, self.baud, timeout=0.2)
            self.simulated = False
            self._running = True
            # 启动接收线程
            self._recv_thread = threading.Thread(target=self._recv_loop, daemon=True)
            self._recv_thread.start()
            return True
        except Exception:
            self.ser = None
            self.simulated = True
            return False

    def _recv_loop(self):
        """接收线程：循环读串口、解析帧、判断心跳应答"""
        buf = bytearray()
        while self._running and self.ser is not None:
            try:
                raw = self.ser.read(1)
                if not raw:
                    continue
                buf.extend(raw)
                # 帧头对齐
                while len(buf) >= 6:
                    if buf[0] != 0xAA:
                        buf.pop(0)
                        continue
                    frame = bytes(buf[:6])
                    ret = SerialMessagePacker.parse(frame)
                    if ret is not None:
                        # 收到心跳应答包
                        if ret["cmd"] == CMD_HEARTBEAT:
                            self._last_hb_recv = time.time()
                        # 这里可以加回调，把其他指令传给上层业务
                    buf = buf[6:]
            except Exception:
                break

    def is_open(self):
        """核心：真实串口下，必须按时收到应答才算连通；模拟模式保持原有逻辑"""
        if self.simulated:
            return True
        if self.ser is None:
            return False
        now = time.time()
        return (now - self._last_hb_recv) < self._timeout

    def disconnect(self):
        self._running = False
        if self.ser:
            self.ser.close()
        self.ser, self.simulated = None, False
        if self._recv_thread is not None:
            self._recv_thread.join(timeout=0.5)

    def send(self, packet: bytes):
        if self.ser and not self.simulated:
            self.ser.write(packet)
        self._last_hb_send = time.time()

    def heartbeat_tick(self, packer):
        now = time.time()
        if now - self._last_hb_send >= 1.0:
            pkt = packer.pack(CMD_HEARTBEAT)
            self.send(pkt)
            self._last_hb_send = now