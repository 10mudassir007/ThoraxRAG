import os

from PIL import Image, ImageOps

mapping = {
 'query-frontal.jpg':'CXR145_IM-0290-1001',
 'query-lateral.jpg':'CXR145_IM-0290-2001',
 'c715.jpg':'CXR715_IM-2277-2001',
 'c2752.jpg':'CXR2752_IM-1202-0001-0001',
 'c1494.jpg':'CXR1494_IM-0319-4001',
 'c1691.jpg':'CXR1691_IM-0453-4001',
 'c3274.jpg':'CXR3274_IM-1555-0001-0001',
 'c378.jpg':'CXR378_IM-1895-4001',
 'c2415.jpg':'CXR2415_IM-0961-1001',
 'c2001.jpg':'CXR2001_IM-0654-8001',
}
for out,i in mapping.items():
    im = Image.open(f'data/NLMCXR_png/{i}.png').convert('L')
    # gentle contrast lift for legibility on a dark stage, clipped to keep film-like highlights
    im = ImageOps.autocontrast(im, cutoff=0.3)
    im.save(f'thoraxrag-promo/assets/{out}', quality=88, optimize=True, progressive=True)
    print(out, im.size, os.path.getsize(f'thoraxrag-promo/assets/{out}'))
