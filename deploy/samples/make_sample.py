"""生成一张"管路测试用"合成图，用于不涉及真实患者数据时验证链路。"""
from PIL import Image, ImageDraw

im = Image.new("RGB", (640, 640), (245, 240, 232))
d = ImageDraw.Draw(im)
d.rectangle([20, 20, 619, 619], outline=(60, 90, 80), width=3)
d.ellipse([160, 120, 480, 520], fill=(226, 138, 146), outline=(150, 60, 70), width=3)
d.arc([220, 150, 420, 420], 200, 340, fill=(250, 245, 240), width=18)
d.text((28, 596), "TEST IMAGE - plumbing check, not a real tongue", fill=(80, 80, 80))
im.save("samples/test_image.jpg", quality=90)
print("samples/test_image.jpg created")
