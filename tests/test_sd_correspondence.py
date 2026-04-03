from PIL import Image, ImageDraw

from anima_manip_raap.vision import SDContactTransfer


def test_transfer_returns_uv_tuple() -> None:
    ref = Image.new("RGB", (64, 64), "black")
    draw_ref = ImageDraw.Draw(ref)
    draw_ref.rectangle((18, 20, 30, 32), fill="white")

    qry = Image.new("RGB", (64, 64), "black")
    draw_qry = ImageDraw.Draw(qry)
    draw_qry.rectangle((40, 42, 52, 54), fill="white")

    transfer = SDContactTransfer(feature_size=32)
    uv = transfer.transfer(ref, qry, (24, 26))
    assert len(uv) == 2
    assert 0 <= uv[0] < 64
    assert 0 <= uv[1] < 64
