#!/usr/bin/env python3
"""
Sync missing tracks from specified YouTube Music playlists into data/songs.json,
downloading covers and extending non-square covers to 512x512 WebP using layered blur.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import requests
import yt_dlp
from PIL import Image, ImageEnhance, ImageFilter

REPO_ROOT = Path(__file__).resolve().parent.parent
SONGS_JSON = REPO_ROOT / "data" / "songs.json"
COVERS_DIR = REPO_ROOT / "covers"
COVER_SIZE = 512

PLAYLISTS = [
    {
        "name": "歌唱参加",
        "id": "PLOK9xLOvh6cw",
        "category": "collab",
        "isLive": False,
        "prefix": "col",
        "default_artist": "ヰ世界情緒",
    },
    {
        "name": "歌ってみた",
        "id": "PL_Y0U3KlPL0dmpNS5ewVWmxOmmWobj0zU",
        "category": "cover",
        "isLive": False,
        "prefix": "cov",
        "default_artist": "ヰ世界情緒",
    },
    {
        "name": "わたしの歌",
        "id": "PL_Y0U3KlPL0c_GRDoMbZsWlBNEoSb10Hh",
        "category": "original",
        "isLive": False,
        "prefix": "orig",
        "default_artist": "ヰ世界情緒",
    },
    {
        "name": "ライブ",
        "id": "PL_Y0U3KlPL0ewj59khj0HzzlrbCbrL4Xn",
        "category": "original",
        "isLive": True,
        "prefix": "orig_live",
        "default_artist": "ヰ世界情緒",
    },
    {
        "name": "わたしたちの歌",
        "id": "PL_Y0U3KlPL0dz_yBRLuOzdTeTSSSSJbM9",
        "category": "vwp",
        "isLive": False,
        "prefix": "vwp",
        "default_artist": "V.W.P",
    },
    {
        "name": "星界の歌",
        "id": "PL_Y0U3KlPL0dfx8hYglC_e92kiScaIsLO",
        "category": "collab",
        "isLive": False,
        "prefix": "col",
        "default_artist": "ヰ世界情緒 feat. 星界",
    },
]

UNAVAILABLE_TITLES = {
    "[private video]",
    "[deleted video]",
    "private video",
    "deleted video",
}


def clean_display_title(raw_title: str) -> str:
    """Extract a clean song title from typical YouTube MV / Cover / Live titles."""
    t = raw_title.strip()

    # 1. Prefer Japanese corner brackets 「...」 (e.g. ヰ世界情緒 #76「深海のフレイム」【オリジナルMV】)
    m = re.search(r"「([^」]+)」", t)
    if m:
        candidate = m.group(1).strip()
        # Strip trailing "feat. ..." inside brackets if present
        candidate = re.sub(r"\s*feat\.?\s+.*$", "", candidate, flags=re.IGNORECASE).strip()
        if candidate:
            return candidate

    # 2. Double corner brackets 『...』 (e.g. 『風の名前』/ MIMI feat.ヰ世界情緒)
    m = re.search(r"『([^』]+)』", t)
    if m:
        candidate = m.group(1).strip()
        if candidate:
            return candidate

    # 3. Curly or straight double/single quotes (e.g. Isekai Joucho #05 "Hydrangea" [Original MV])
    for pat in (r"“([^”]+)”", r'"([^"]+)"', r"'([^']{2,})'"):
        m = re.search(pat, t)
        if m:
            candidate = m.group(1).strip()
            candidate = re.sub(r"\s*[\(\[（]?feat\.?\s+[^\)\]）]*[\)\]）]?", "", candidate, flags=re.IGNORECASE).strip()
            if candidate:
                return candidate

    # 4. Fallback: strip 【...】 tags, [feat. ...], [Original MV], (cover), etc.
    t = re.sub(r"【[^】]*】", " ", t)
    t = re.sub(r"\[[^\]]*(?:feat\.|MV|Official|Cover|Original)[^\]]*\]", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"\([^\)]*(?:feat\.|ft\.|MV|Official|Cover|Original)[^\)]*\)", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*(?:Official\s*(?:Music\s*)?Video|Official\s*MV|Music\s*Video|Lyric\s*Video)\s*$", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*(?:covered\s+by|cover\.?|by)\s+.*$", "", t, flags=re.IGNORECASE)

    # Split on common title/artist separators and drop artist-only parts
    artist_hint = re.compile(
        r"(?:ヰ世界情緒|Isekai\s*joucho|V\.W\.P|星界|花譜|理芽|春猿火|幸祜|MIMI|MAISONdes|Aiobahn|LOLUET|feat\.|ft\.|from\s+神椿)",
        re.IGNORECASE,
    )
    parts = re.split(r"\s*(?:/|／|\||｜| - | – | — )\s*", t)
    parts = [p.strip(" 「」『』\"'　") for p in parts if p.strip(" 「」『』\"'　")]
    if len(parts) >= 2:
        non_artist = [p for p in parts if not artist_hint.search(p)]
        if non_artist:
            return non_artist[0]
        return parts[0]

    t = t.strip(" 「」『』\"'　")
    return t if t else raw_title.strip()


def normalize_title(title: str) -> str:
    """Normalize a title for deduplication comparison."""
    s = unicodedata.normalize("NFKC", title).lower()
    # Remove bracketed annotations
    s = re.sub(r"【[^】]*】", "", s)
    s = re.sub(r"\([^)]*\)", "", s)
    s = re.sub(r"\[[^\]]*\]", "", s)
    # Keep only word characters (letters, digits, CJK, kana)
    s = re.sub(r"[^\w\u3040-\u30ff\u3400-\u9fff]+", "", s)
    return s


def trim_black_bars(img: Image.Image, threshold: int = 12) -> Image.Image:
    """Trim uniform dark letterbox bars (common on YouTube hqdefault 4:3 thumbnails)."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w < 16 or h < 16:
        return rgb

    pixels = rgb.load()
    top = 0
    while top < h // 3:
        row_max = max(max(pixels[x, top]) for x in range(0, w, max(1, w // 32)))
        if row_max > threshold:
            break
        top += 1

    bottom = h - 1
    while bottom > (2 * h) // 3:
        row_max = max(max(pixels[x, bottom]) for x in range(0, w, max(1, w // 32)))
        if row_max > threshold:
            break
        bottom -= 1

    if top > 2 or bottom < h - 3:
        cropped = rgb.crop((0, top, w, bottom + 1))
        if cropped.height >= h * 0.5:
            return cropped
    return rgb


def make_square_blur_pad(img: Image.Image, size: int = COVER_SIZE) -> Image.Image:
    """
    Convert an image to a square of `size x size`.
    If non-square, extend to square using a blurred zoomed background + centered sharp foreground.
    """
    rgb = trim_black_bars(img)
    w, h = rgb.size
    ratio_diff = abs(w - h) / max(w, h)

    if ratio_diff <= 0.03:
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        return rgb.crop((left, top, left + side, top + side)).resize(
            (size, size), Image.Resampling.LANCZOS
        )

    # 1. Background: scale to cover square, center-crop, blur, slightly darken
    scale_cover = max(size / w, size / h)
    bg_w = max(size, int(round(w * scale_cover)))
    bg_h = max(size, int(round(h * scale_cover)))
    bg = rgb.resize((bg_w, bg_h), Image.Resampling.LANCZOS)
    bg_left = (bg_w - size) // 2
    bg_top = (bg_h - size) // 2
    bg = bg.crop((bg_left, bg_top, bg_left + size, bg_top + size))
    bg = bg.filter(ImageFilter.GaussianBlur(radius=24))
    bg = ImageEnhance.Brightness(bg).enhance(0.82)

    # 2. Foreground: scale to fit inside square, center-paste
    scale_fit = min(size / w, size / h)
    fg_w = max(1, int(round(w * scale_fit)))
    fg_h = max(1, int(round(h * scale_fit)))
    fg = rgb.resize((fg_w, fg_h), Image.Resampling.LANCZOS)
    paste_x = (size - fg_w) // 2
    paste_y = (size - fg_h) // 2
    bg.paste(fg, (paste_x, paste_y))
    return bg


def pick_thumbnail_urls(entry: dict[str, Any]) -> list[str]:
    """Return candidate thumbnail URLs ordered from best to fallback."""
    urls: list[str] = []
    thumbs = entry.get("thumbnails") or []
    # Prefer larger thumbnails
    sorted_thumbs = sorted(
        (t for t in thumbs if isinstance(t, dict) and t.get("url")),
        key=lambda t: (t.get("width") or 0) * (t.get("height") or 0),
        reverse=True,
    )
    for t in sorted_thumbs:
        u = t["url"]
        if u not in urls:
            urls.append(u)

    vid = entry.get("id")
    if vid:
        for variant in ("maxresdefault.jpg", "sddefault.jpg", "hqdefault.jpg"):
            u = f"https://i.ytimg.com/vi/{vid}/{variant}"
            if u not in urls:
                urls.append(u)
    return urls


def download_and_save_cover(entry: dict[str, Any], dest_path: Path) -> bool:
    """Download best available thumbnail, blur-pad to square WebP, and save."""
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    for url in pick_thumbnail_urls(entry):
        try:
            resp = session.get(url, timeout=15)
            if resp.status_code != 200 or not resp.content:
                continue
            with Image.open(io.BytesIO(resp.content)) as im:
                # Skip tiny 120x90 placeholder images
                if im.width < 150 or im.height < 100:
                    continue
                square = make_square_blur_pad(im, COVER_SIZE)
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                square.save(dest_path, format="WEBP", quality=88, method=6)
                return True
        except Exception:
            continue
    return False


def fetch_playlist_entries(playlist_id: str) -> list[dict[str, Any]]:
    """Fetch flat playlist entries using yt-dlp."""
    ydl_opts = {
        "extract_flat": "in_playlist",
        "quiet": True,
        "no_warnings": True,
        "ignoreerrors": True,
        "skip_download": True,
    }
    urls = [
        f"https://music.youtube.com/playlist?list={playlist_id}",
        f"https://www.youtube.com/playlist?list={playlist_id}",
    ]
    for url in urls:
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if info and info.get("entries"):
                    return [e for e in info["entries"] if isinstance(e, dict)]
        except Exception as exc:
            print(f"[WARN] Failed to fetch {url}: {exc}", file=sys.stderr)
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync YouTube Music playlists into data/songs.json")
    parser.add_argument("--dry-run", action="store_true", help="Do not write songs.json or download covers")
    args = parser.parse_args()

    if not SONGS_JSON.exists():
        print(f"[ERROR] {SONGS_JSON} not found.", file=sys.stderr)
        return 1

    songs: list[dict[str, Any]] = json.loads(SONGS_JSON.read_text(encoding="utf-8"))

    existing_ids: set[str] = {s.get("id", "") for s in songs}
    existing_keys: set[tuple[str, bool]] = set()
    for s in songs:
        norm = normalize_title(s.get("title", ""))
        if norm:
            existing_keys.add((norm, bool(s.get("isLive", False))))

    added: list[dict[str, Any]] = []

    for pl in PLAYLISTS:
        print(f"Fetching playlist [{pl['name']}] ({pl['id']})...")
        entries = fetch_playlist_entries(pl["id"])
        print(f"  -> {len(entries)} entries found")

        for entry in entries:
            raw_title = (entry.get("title") or "").strip()
            vid = (entry.get("id") or "").strip()
            if not raw_title or not vid:
                continue
            if raw_title.lower() in UNAVAILABLE_TITLES:
                continue

            display_title = clean_display_title(raw_title)
            norm = normalize_title(display_title) or normalize_title(raw_title)
            is_live = bool(pl["isLive"])
            song_id = f"{pl['prefix']}_{hashlib.md5(vid.encode('utf-8')).hexdigest()[:8]}"

            if song_id in existing_ids or (norm and (norm, is_live) in existing_keys):
                continue

            artist = (entry.get("uploader") or entry.get("channel") or "").strip()
            if not artist or artist.lower().endswith(" - topic"):
                artist = artist[:-8].strip() if artist.lower().endswith(" - topic") else pl["default_artist"]
            if not artist:
                artist = pl["default_artist"]

            cover_rel = ""
            source = "itunes_fallback"
            cover_path = COVERS_DIR / f"{song_id}.webp"

            if args.dry_run:
                print(f"  [DRY-RUN] + {display_title} ({pl['category']}, live={is_live}, id={song_id})")
            else:
                if download_and_save_cover(entry, cover_path):
                    cover_rel = f"./covers/{song_id}.webp"
                    source = "local"
                print(f"  + {display_title} ({pl['category']}, live={is_live}, cover={bool(cover_rel)})")

            new_song = {
                "id": song_id,
                "title": display_title,
                "zh": "",
                "category": pl["category"],
                "isLive": is_live,
                "liveName": "",
                "artist": artist,
                "cover": cover_rel,
                "source": source,
            }
            added.append(new_song)
            existing_ids.add(song_id)
            if norm:
                existing_keys.add((norm, is_live))

    if not added:
        print("No new songs found. Everything is up to date.")
        return 0

    print(f"Total new songs to add: {len(added)}")
    if not args.dry_run:
        songs.extend(added)
        SONGS_JSON.write_text(
            json.dumps(songs, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Updated {SONGS_JSON} (total: {len(songs)} songs).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
