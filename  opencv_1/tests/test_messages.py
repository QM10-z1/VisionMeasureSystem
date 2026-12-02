from messages import PacketCodec, VisionPacket, CMD_VISION_RESULT


def test_signed_packet_checksum():
    codec = PacketCodec()
    frame = codec.pack(CMD_VISION_RESULT, VisionPacket(-10, 20, -5))
    assert len(frame) == 6 and codec.valid(frame)


def test_out_of_range_clamped():
    """越界参数被钳位到 int8 边界，不抛异常，帧仍合法。"""
    codec = PacketCodec()
    # dx=200 应钳到 127；dy=-300 应钳到 -128；theta=999 应钳到 127
    frame = codec.pack(CMD_VISION_RESULT, VisionPacket(200, -300, 999))
    assert len(frame) == 6
    assert codec.valid(frame)
    # 解包核对钳位结果：帧内 dx=127, dy=-128, theta=127
    import struct
    _, _, dx, dy, theta = struct.unpack(">BBbbb", frame[:5])
    assert dx == 127
    assert dy == -128
    assert theta == 127