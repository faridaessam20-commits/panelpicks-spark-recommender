"""Original SVG mascots for Inky's Comic Shop (drawn for this project).

Inky   - the shop keeper, a living ink bottle who *draws* your next reads.
Poppy  - Popularity baseline   (megaphone: "everyone's reading this!")
Nell   - Item-based CF          (the friendly neighbour who knows what readers like you loved)
Max    - ALS matrix factorisation (a robot who finds hidden taste factors)
Tess   - Content-based TF-IDF   (a detective who reads the shelves / tags)
"""
from __future__ import annotations

OUTLINE = "#1d1d1f"

CSS = """
<style>
.char svg {overflow: visible;}
.bob {animation: pp-bob 2.6s ease-in-out infinite; transform-box: view-box;}
.bounce {animation: pp-bounce 1.8s ease-in-out infinite; transform-box: view-box;}
.blink {animation: pp-blink 4.2s infinite; transform-box: fill-box; transform-origin: center;}
.drawing .pen {animation: pp-scribble .28s ease-in-out infinite alternate; transform-box: view-box;
               transform-origin: 150px 150px;}
.thinking .bubble-dots circle {animation: pp-dot 1.2s infinite;}
.thinking .bubble-dots circle:nth-child(2) {animation-delay: .2s}
.thinking .bubble-dots circle:nth-child(3) {animation-delay: .4s}
.antenna {animation: pp-glow 1.4s ease-in-out infinite;}
.lens {animation: pp-peek 3s ease-in-out infinite; transform-box: view-box;}
@keyframes pp-bob {50% {transform: translateY(-7px)}}
@keyframes pp-bounce {0%,100% {transform: translateY(0)} 40% {transform: translateY(-9px)} 60% {transform: translateY(-2px)}}
@keyframes pp-blink {0%,93%,100% {transform: scaleY(1)} 96% {transform: scaleY(.08)}}
@keyframes pp-scribble {from {transform: rotate(-10deg) translate(-3px, 2px)} to {transform: rotate(8deg) translate(3px,-2px)}}
@keyframes pp-dot {0%,100% {opacity:.2} 50% {opacity:1}}
@keyframes pp-glow {50% {fill: #FFE066}}
@keyframes pp-peek {50% {transform: translate(-6px, 3px)}}
</style>
"""


def inky(mood: str = "happy", size: int = 190) -> str:
    """mood: happy | thinking | drawing | wow"""
    mouth = {
        "happy": f'<path d="M84 136 Q100 152 116 136" stroke="{OUTLINE}" stroke-width="5" fill="none" stroke-linecap="round"/>',
        "drawing": f'<path d="M86 138 Q100 146 114 138" stroke="{OUTLINE}" stroke-width="5" fill="none" stroke-linecap="round"/>'
                   '<path d="M108 141 q6 6 2 11" stroke="#E4572E" stroke-width="5" fill="none" stroke-linecap="round"/>',
        "thinking": f'<ellipse cx="104" cy="141" rx="6" ry="7" fill="{OUTLINE}"/>',
        "wow": f'<ellipse cx="100" cy="142" rx="11" ry="13" fill="{OUTLINE}"/><ellipse cx="100" cy="148" rx="6" ry="5" fill="#E4572E"/>',
    }[mood]
    pupils_dx = {"thinking": (-4, -6), "drawing": (6, 4)}.get(mood, (3, 2))
    px, py = pupils_dx
    brows = ""
    if mood == "thinking":
        brows = (f'<path d="M64 90 L90 96" stroke="{OUTLINE}" stroke-width="5" stroke-linecap="round"/>'
                 f'<path d="M110 92 L136 86" stroke="{OUTLINE}" stroke-width="5" stroke-linecap="round"/>')
    elif mood == "wow":
        brows = (f'<path d="M64 86 Q77 78 90 86" stroke="{OUTLINE}" stroke-width="5" fill="none" stroke-linecap="round"/>'
                 f'<path d="M110 86 Q123 78 136 86" stroke="{OUTLINE}" stroke-width="5" fill="none" stroke-linecap="round"/>')
    thought = ""
    if mood == "thinking":
        thought = ('<g class="bubble-dots"><circle cx="168" cy="40" r="6" fill="#fff" stroke="#1d1d1f" stroke-width="3"/>'
                   '<circle cx="182" cy="22" r="8" fill="#fff" stroke="#1d1d1f" stroke-width="3"/>'
                   '<circle cx="198" cy="2" r="10" fill="#fff" stroke="#1d1d1f" stroke-width="3"/></g>')
    return f"""
<div class="char inky {mood}" style="width:{size}px">
<svg viewBox="0 0 210 250" width="{size}" xmlns="http://www.w3.org/2000/svg">
 <ellipse cx="100" cy="238" rx="58" ry="9" fill="#000" opacity=".13"/>
 {thought}
 <g class="bob">
  <path d="M96 4 q8 10 0 16 q-8 -6 0 -16z" fill="#24304F" stroke="{OUTLINE}" stroke-width="3"/>
  <rect x="76" y="20" width="48" height="30" rx="7" fill="#C68B59" stroke="{OUTLINE}" stroke-width="4"/>
  <path d="M84 28 h8 M100 32 h10 M86 40 h6" stroke="#8C5A33" stroke-width="3" stroke-linecap="round"/>
  <rect x="68" y="46" width="64" height="18" rx="5" fill="#2E3A59" stroke="{OUTLINE}" stroke-width="4"/>
  <path d="M38 84 Q38 62 68 62 L132 62 Q162 62 162 84 L162 204 Q162 228 136 228 L64 228 Q38 228 38 204 Z"
        fill="#24304F" stroke="{OUTLINE}" stroke-width="5"/>
  <path d="M40 120 Q70 108 100 120 T160 118 L160 204 Q160 226 136 226 L64 226 Q40 226 40 204 Z" fill="#1A2440"/>
  <path d="M52 96 Q53 78 70 75" stroke="#fff" stroke-width="7" stroke-linecap="round" fill="none" opacity=".5"/>
  <circle cx="58" cy="108" r="4" fill="#fff" opacity=".45"/>
  <rect x="52" y="168" width="96" height="40" rx="7" fill="#FFF3C4" stroke="{OUTLINE}" stroke-width="4" transform="rotate(-3 100 188)"/>
  <text x="100" y="197" text-anchor="middle" font-family="Bangers, Impact, sans-serif" font-size="24"
        fill="#E4572E" transform="rotate(-3 100 188)" letter-spacing="2">INKY</text>
  {brows}
  <g class="blink">
   <ellipse cx="78" cy="112" rx="17" ry="19" fill="#fff" stroke="{OUTLINE}" stroke-width="3.5"/>
   <ellipse cx="122" cy="112" rx="17" ry="19" fill="#fff" stroke="{OUTLINE}" stroke-width="3.5"/>
   <circle cx="{78 + px}" cy="{114 + py}" r="8" fill="{OUTLINE}"/>
   <circle cx="{122 + px}" cy="{114 + py}" r="8" fill="{OUTLINE}"/>
   <circle cx="{81 + px}" cy="{110 + py}" r="3" fill="#fff"/>
   <circle cx="{125 + px}" cy="{110 + py}" r="3" fill="#fff"/>
  </g>
  <ellipse cx="60" cy="138" rx="9" ry="5" fill="#FF8FA3" opacity=".75"/>
  <ellipse cx="140" cy="138" rx="9" ry="5" fill="#FF8FA3" opacity=".75"/>
  {mouth}
  <path d="M40 150 Q20 160 24 180" stroke="{OUTLINE}" stroke-width="6" fill="none" stroke-linecap="round"/>
  <circle cx="24" cy="182" r="7" fill="#24304F" stroke="{OUTLINE}" stroke-width="3"/>
  <g class="pen">
   <path d="M160 150 Q182 146 186 128" stroke="{OUTLINE}" stroke-width="6" fill="none" stroke-linecap="round"/>
   <circle cx="186" cy="126" r="7" fill="#24304F" stroke="{OUTLINE}" stroke-width="3"/>
   <path d="M178 150 L198 96" stroke="{OUTLINE}" stroke-width="4"/>
   <path d="M198 96 Q214 70 196 52 Q190 80 186 100 Z" fill="#FB8500" stroke="{OUTLINE}" stroke-width="3"/>
   <path d="M196 58 L190 92" stroke="#C1121F" stroke-width="2"/>
   <path d="M176 154 l-4 10 l8 -6 z" fill="{OUTLINE}"/>
  </g>
 </g>
</svg></div>"""


def poppy(size: int = 120) -> str:
    return f"""
<div class="char" style="width:{size}px"><svg viewBox="0 0 130 130" width="{size}" xmlns="http://www.w3.org/2000/svg">
 <ellipse cx="62" cy="124" rx="36" ry="5" fill="#000" opacity=".12"/>
 <g class="bounce">
  <path d="M18 20 l4 9 l9 1 l-7 6 l2 9 l-8 -5 l-8 5 l2 -9 l-7 -6 l9 -1z" fill="#FFE066" stroke="{OUTLINE}" stroke-width="2"/>
  <circle cx="60" cy="72" r="42" fill="#FFB703" stroke="{OUTLINE}" stroke-width="4"/>
  <path d="M30 50 Q40 34 58 32" stroke="#fff" stroke-width="5" fill="none" stroke-linecap="round" opacity=".6"/>
  <g class="blink"><circle cx="46" cy="66" r="6" fill="{OUTLINE}"/><circle cx="72" cy="66" r="6" fill="{OUTLINE}"/></g>
  <path d="M42 84 Q59 104 78 84 Z" fill="#9C2C0C" stroke="{OUTLINE}" stroke-width="3"/>
  <ellipse cx="36" cy="80" rx="6" ry="3.5" fill="#FF8FA3"/><ellipse cx="84" cy="80" rx="6" ry="3.5" fill="#FF8FA3"/>
  <path d="M98 60 L124 44 L124 92 L98 78 Z" fill="#E4572E" stroke="{OUTLINE}" stroke-width="3.5"/>
  <rect x="90" y="60" width="10" height="18" rx="3" fill="#C1121F" stroke="{OUTLINE}" stroke-width="3"/>
  <path d="M128 52 q8 4 0 10 M128 74 q10 6 0 14" stroke="{OUTLINE}" stroke-width="3" fill="none" stroke-linecap="round"/>
 </g></svg></div>"""


def nell(size: int = 120) -> str:
    return f"""
<div class="char" style="width:{size}px"><svg viewBox="0 0 130 130" width="{size}" xmlns="http://www.w3.org/2000/svg">
 <ellipse cx="62" cy="124" rx="36" ry="5" fill="#000" opacity=".12"/>
 <g class="bob">
  <circle cx="18" cy="70" r="12" fill="#BDD5FF" stroke="{OUTLINE}" stroke-width="3"/>
  <circle cx="108" cy="74" r="12" fill="#BDD5FF" stroke="{OUTLINE}" stroke-width="3"/>
  <circle cx="15" cy="67" r="2" fill="{OUTLINE}"/><circle cx="22" cy="67" r="2" fill="{OUTLINE}"/>
  <circle cx="105" cy="71" r="2" fill="{OUTLINE}"/><circle cx="112" cy="71" r="2" fill="{OUTLINE}"/>
  <path d="M28 18 L62 0 L96 18 Z" fill="#E4572E" stroke="{OUTLINE}" stroke-width="3.5"/>
  <rect x="24" y="16" width="76" height="96" rx="34" fill="#3A86FF" stroke="{OUTLINE}" stroke-width="4"/>
  <g class="blink">
   <circle cx="48" cy="56" r="13" fill="#fff" stroke="{OUTLINE}" stroke-width="3.5"/>
   <circle cx="76" cy="56" r="13" fill="#fff" stroke="{OUTLINE}" stroke-width="3.5"/>
   <circle cx="50" cy="58" r="5" fill="{OUTLINE}"/><circle cx="78" cy="58" r="5" fill="{OUTLINE}"/>
  </g>
  <path d="M61 56 h4" stroke="{OUTLINE}" stroke-width="3.5"/>
  <path d="M48 80 Q62 92 76 80" stroke="{OUTLINE}" stroke-width="4" fill="none" stroke-linecap="round"/>
  <path d="M62 100 c-6 -6 -12 0 0 8 c12 -8 6 -14 0 -8z" fill="#FF8FA3" stroke="{OUTLINE}" stroke-width="2"/>
 </g></svg></div>"""


def max_robot(size: int = 120) -> str:
    return f"""
<div class="char" style="width:{size}px"><svg viewBox="0 0 130 130" width="{size}" xmlns="http://www.w3.org/2000/svg">
 <ellipse cx="62" cy="124" rx="36" ry="5" fill="#000" opacity=".12"/>
 <g class="bob">
  <path d="M62 22 V8" stroke="{OUTLINE}" stroke-width="4"/>
  <circle class="antenna" cx="62" cy="7" r="6" fill="#C77DFF" stroke="{OUTLINE}" stroke-width="3"/>
  <rect x="22" y="22" width="80" height="62" rx="12" fill="#8338EC" stroke="{OUTLINE}" stroke-width="4"/>
  <rect x="32" y="34" width="60" height="32" rx="6" fill="#1A1033" stroke="{OUTLINE}" stroke-width="3"/>
  <path d="M42 34 V66 M52 34 V66 M62 34 V66 M72 34 V66 M82 34 V66 M32 44 H92 M32 56 H92" stroke="#3D2A66" stroke-width="1.5"/>
  <g class="blink"><rect x="40" y="42" width="12" height="12" rx="2" fill="#7CFFCB"/>
     <rect x="72" y="42" width="12" height="12" rx="2" fill="#7CFFCB"/></g>
  <path d="M50 74 h24" stroke="#C77DFF" stroke-width="4" stroke-linecap="round"/>
  <rect x="14" y="44" width="8" height="18" rx="3" fill="#C77DFF" stroke="{OUTLINE}" stroke-width="3"/>
  <rect x="102" y="44" width="8" height="18" rx="3" fill="#C77DFF" stroke="{OUTLINE}" stroke-width="3"/>
  <rect x="36" y="86" width="52" height="28" rx="8" fill="#6A2BC2" stroke="{OUTLINE}" stroke-width="4"/>
  <text x="62" y="106" text-anchor="middle" font-family="monospace" font-size="13" font-weight="bold" fill="#7CFFCB">U·Vᵀ</text>
 </g></svg></div>"""


def tess(size: int = 120) -> str:
    return f"""
<div class="char" style="width:{size}px"><svg viewBox="0 0 130 130" width="{size}" xmlns="http://www.w3.org/2000/svg">
 <ellipse cx="62" cy="124" rx="36" ry="5" fill="#000" opacity=".12"/>
 <g class="bob">
  <path d="M30 70 Q30 26 60 26 Q92 26 92 70 Q92 116 60 116 Q30 116 30 70 Z" fill="#FB8500" stroke="{OUTLINE}" stroke-width="4"/>
  <path d="M26 36 Q60 4 96 36 Q60 26 26 36 Z" fill="#8C5A33" stroke="{OUTLINE}" stroke-width="3.5"/>
  <path d="M30 34 Q60 20 92 34" stroke="#6B4226" stroke-width="3" fill="none"/>
  <path d="M90 32 l14 -4 l-6 10 z" fill="#8C5A33" stroke="{OUTLINE}" stroke-width="3"/>
  <g class="blink"><circle cx="50" cy="62" r="5.5" fill="{OUTLINE}"/></g>
  <path d="M46 86 Q56 92 66 84" stroke="{OUTLINE}" stroke-width="3.5" fill="none" stroke-linecap="round"/>
  <ellipse cx="42" cy="76" rx="5" ry="3" fill="#FF8FA3"/>
  <g class="lens">
   <path d="M94 88 L112 108" stroke="{OUTLINE}" stroke-width="7" stroke-linecap="round"/>
   <circle cx="80" cy="66" r="20" fill="#DFF6FF" fill-opacity=".85" stroke="{OUTLINE}" stroke-width="4"/>
   <circle cx="77" cy="64" r="9" fill="#fff" stroke="{OUTLINE}" stroke-width="2.5"/>
   <circle cx="79" cy="66" r="4.5" fill="{OUTLINE}"/>
   <path d="M68 54 Q72 50 78 50" stroke="#fff" stroke-width="3" fill="none" stroke-linecap="round"/>
  </g>
  <rect x="6" y="88" width="22" height="14" rx="3" fill="#FFF3C4" stroke="{OUTLINE}" stroke-width="2.5" transform="rotate(-12 17 95)"/>
  <text x="17" y="99" text-anchor="middle" font-size="9" font-weight="bold" fill="#E4572E" transform="rotate(-12 17 95)">#tag</text>
 </g></svg></div>"""


ADVISORS = {
    "popularity": {"name": "Poppy", "role": "the Crowd-Pleaser", "model": "Popularity baseline",
                   "color": "#FFB703", "draw": poppy,
                   "line": "Everybody's reading these! You can't go wrong with the hits."},
    "item_cf": {"name": "Nell", "role": "the Neighbour", "model": "Item-based CF",
                "color": "#3A86FF", "draw": nell,
                "line": "I asked the readers who loved your picks what they read next."},
    "als": {"name": "Max", "role": "the Matrix Robot", "model": "ALS (implicit)",
            "color": "#8338EC", "draw": max_robot,
            "line": "Beep! I mapped your taste onto hidden factors and searched the whole shop."},
    "content": {"name": "Tess", "role": "the Tag Detective", "model": "Content-based TF-IDF",
                "color": "#FB8500", "draw": tess,
                "line": "I read every shelf tag and blurb. These comics share your Shelf DNA."},
}

# the shop keeper mixes the advice of Nell, Max and Tess
INKY = {"name": "Inky", "model": "Hybrid", "color": "#FFD23F"}
