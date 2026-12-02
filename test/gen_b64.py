import base64

img_names = ["icon0.png", "icon1.png", "icon2.png"]

for name in img_names:
    with open(name, "rb") as f:
        data = base64.b64encode(f.read()).decode("ascii")
    # 直接双引号包裹，不要三重引号
    print(f'"data:image/png;base64,{data}",')