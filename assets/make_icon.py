#!/usr/bin/env python3
"""Draws Stoop's icon: a falcon in its stoop, the dive it is named for.

Writes the SVGs beside this file. With --app it also makes the app's icon and
the menu bar's, which needs rsvg-convert (librsvg) and iconutil (Xcode)."""
import os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

# The bird from its left side, flying level to the left, its middle at 0,0. It
# is turned to dive.
BODY = ('M -346 52 C -352 26 -340 4 -316 -8 C -300 -52 -258 -84 -204 -84 C -160 -84 -124 -76 -84 -72 '
        'C 40 -60 190 -22 372 38 L 352 92 C 240 84 170 92 90 108 C -20 130 -130 122 -196 72 '
        'C -222 52 -246 40 -274 34 C -296 30 -318 30 -330 36 C -338 40 -342 46 -346 52 Z')
WING = 'M -132 -34 C -60 -112 60 -128 180 -112 C 270 -100 350 -84 428 -92 C 350 -20 240 46 110 62 C 0 76 -110 44 -132 -34 Z'
EYE = (-246, -22, 13)
DIVE = 'rotate(-52)'


def icon():
    # Apple's grid: an 824 tile in 1024, corners of 185.
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024">
<defs>
<linearGradient id="sky" x1="0.2" y1="0" x2="0.7" y2="1"><stop offset="0" stop-color="#6a4dff"/><stop offset="0.5" stop-color="#2a62ff"/><stop offset="1" stop-color="#12c2ee"/></linearGradient>
<radialGradient id="glow" cx="0.95" cy="0" r="0.8"><stop offset="0" stop-color="#ff6fb8" stop-opacity="0.85"/><stop offset="1" stop-color="#ff6fb8" stop-opacity="0"/></radialGradient>
<linearGradient id="wing" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#dfe9ff"/><stop offset="1" stop-color="#b9c8ff"/></linearGradient>
<clipPath id="tile"><rect x="100" y="100" width="824" height="824" rx="185"/></clipPath>
<mask id="gap" maskUnits="userSpaceOnUse" x="-500" y="-500" width="1000" height="1000"><rect x="-500" y="-500" width="1000" height="1000" fill="#fff"/><path d="{WING}" fill="#000" stroke="#000" stroke-width="26" stroke-linejoin="round"/><circle cx="{EYE[0]}" cy="{EYE[1]}" r="{EYE[2]}" fill="#000"/></mask>
</defs>
<g clip-path="url(#tile)">
<rect x="100" y="100" width="824" height="824" fill="url(#sky)"/>
<rect x="100" y="100" width="824" height="824" fill="url(#glow)"/>
<g transform="translate(486 541) {DIVE} scale(0.95)"><path d="{BODY}" fill="#fff" mask="url(#gap)"/><path d="{WING}" fill="url(#wing)"/></g>
</g>
</svg>
'''


def mark(colour='#000000'):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="-392 -424 820 820">
<mask id="gap" maskUnits="userSpaceOnUse" x="-500" y="-500" width="1000" height="1000"><rect x="-500" y="-500" width="1000" height="1000" fill="#fff"/><path d="{WING}" fill="#000" stroke="#000" stroke-width="40" stroke-linejoin="round"/></mask>
<g transform="{DIVE}" fill="{colour}"><path d="{BODY}" mask="url(#gap)"/><path d="{WING}"/></g>
</svg>
'''


def main():
    open(f'{HERE}/icon.svg', 'w').write(icon())
    open(f'{HERE}/mark.svg', 'w').write(mark())
    if '--app' not in sys.argv:
        return
    png = lambda src, px, to: subprocess.run(['rsvg-convert', '-w', str(px), '-h', str(px), f'{HERE}/{src}', '-o', to], check=True)
    macos = f'{HERE}/../macos'
    with tempfile.TemporaryDirectory() as d:
        s = f'{d}/Stoop.iconset'
        os.mkdir(s)
        for n in (16, 32, 128, 256, 512):
            png('icon.svg', n, f'{s}/icon_{n}x{n}.png')
            png('icon.svg', 2 * n, f'{s}/icon_{n}x{n}@2x.png')
        subprocess.run(['iconutil', '-c', 'icns', s, '-o', f'{macos}/Stoop.icns'], check=True)
    png('mark.svg', 54, f'{macos}/menubar.png')
    png('icon.svg', 512, f'{HERE}/icon.png')


main()
