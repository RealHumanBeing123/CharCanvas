# CharCanvas

Turn any picture into text art (ASCII art). Works offline on Windows; no AI models, no accounts, nothing to download after install.

- **Five styles:** classic letters, outline (`/ \ | -` along edges), shape match, braille dots, half blocks.
- **Live preview** next to the original. Every slider updates the result as you move it.
- **Copy it as text** and paste it into a chat, email or document, or save it as `.txt`, `.md`, `.html`, colour terminal `.ansi`, or a `.png` picture.
- **Colour** is optional (HTML, ANSI, picture, and "Copy with colours" for Word/email).
- Convert a **whole folder** at once, or use the **command line**.

<img width="1920" height="1050" alt="CC3" src="https://github.com/user-attachments/assets/4ec17080-bf95-4206-9afd-66d5bfa44b7f" />

<img width="264" height="121" alt="cc4" src="https://github.com/user-attachments/assets/cc110a4f-0882-4378-9748-ff14452cecb2" />

<img width="260" height="131" alt="cc5" src="https://github.com/user-attachments/assets/747d8cb0-bbef-4e40-97a8-e019e8176554" />

<img width="264" height="66" alt="cc6" src="https://github.com/user-attachments/assets/f37cb5fc-6e8a-434c-a80f-817ddf937632" />


## Start it (Windows)

1. Unzip the folder anywhere.
2. Double-click **`install_and_run.bat`** the first time (it sets itself up; needs internet once). If you have no suitable Python it fetches a private Python 3.12 for you.
3. Next time just double-click **`run_charcanvas.bat`**.

Optional: **`build_exe.bat`** makes a normal `CharCanvas.exe` in `dist\CharCanvas`.

## Using it

1. **Open…** a picture, drag one onto the window, or copy one and press **Ctrl+V**.
2. Pick a **style** and a **width** (how many characters across). 100 is a good start; more = more detail.
3. Adjust brightness/contrast until it looks right. "Light letters on a dark page" should be ticked if you will view it on a dark background, and unticked for dark text on white paper (printing).
4. Get it out:
   - **Copy text**: plain text for pasting anywhere. **Use a fixed-width font** (Consolas, Courier New) in the place you paste, or the lines will not line up.
   - **Copy with colours**: for Word, email and other apps that accept formatted text. Apps that only take plain text receive the plain version.
   - **Copy picture** / **Save as…**: `.txt`, `.md`, `.html`, `.ansi`, `.png`.
   - The **Text** tab shows the raw text; you can select and copy from it too.

### Which style?

| Style | Good for |
|---|---|
| Braille dots | Photos and fine detail. Needs a font with braille characters wherever you paste it (most modern apps have one). |
| Half blocks | Chunky "pixel" look; with colour it looks like a small photo in a terminal. |
| Classic | The traditional look. Pick the *Detailed* character set for more shades. |
| Shape match | Picks the letter whose strokes follow the picture's lines (needs width ≤ 400). |
| Outline | Draws `/ \ | -` along edges; good for drawings and logos. |

**Dithering** (Floyd–Steinberg) mixes characters to imitate shades they don't have. It makes photos far more faithful in braille/half-block styles.

## Command line

```
python -m charcanvas photo.jpg -w 120 --style braille --dither fs
python -m charcanvas photo.jpg -w 100 --color -o art.html
python -m charcanvas "C:\pictures" --out-dir "C:\art" --format png --style shape
python -m charcanvas photo.png --chars " .oO@" --light-page
```
(In the installed folder use `.venv\Scripts\python.exe -m charcanvas ...`.) `python -m charcanvas --help` lists everything. Without `-o` the text is printed to the screen.

## What was tested

70 automatic tests, run on Linux with a virtual screen:

- Each style gives the right characters on made-up pictures: gradients go light→dark, braille dots land in the correct dot positions, half blocks show the right halves, outline picks `| - / \` for vertical, horizontal and both diagonal edges, shape match chooses `|` and `-` for bars.
- The fast Floyd–Steinberg code gives exactly the same answer as the plain textbook version.
- All five save formats; text copy/paste to the clipboard; window updates live; the newest slider position wins; settings are remembered; folder conversion reports broken files; the command line.
- **Measured faithfulness** (how close the text, viewed from afar, is to the original; higher is better, on photos from scikit-image): simple ramp ≈ 14–15 dB, detailed ramp ≈ 18–19 dB, shape match ≈ 26–32 dB, braille/half blocks with Floyd–Steinberg ≈ 31–40 dB. These measure overall brightness, not how pretty it is.

## What was NOT tested

- **Windows itself**, the `.bat` installer and the `.exe` build (everything ran on Linux). The logic is plain Python, but expect to report a snag if one shows up.
- Looks on your screen: the picture preview is drawn by CharCanvas with the bundled font, so what you save as `.png` matches it exactly. Pasted *text* is drawn by the other app, with its font, so spacing, braille and block characters can look different there.
- Very large or unusual files (CMYK TIFFs, huge panoramas), and animated GIFs (only the first frame is used).
- Real-world copy/paste into Word, Discord, Slack, etc.

## Limits

- Letters are not perfectly square, so the height is estimated with the **Letter shape** value (0.50 suits most fonts). If your font is squarer, raise it.
- Pictures above about 2400 px are shrunk for the preview and conversion (no visible loss at text-art sizes).
- `.png` output keeps letter size modest (up to ~60 megapixels); bigger art gets smaller letters automatically.
- No animation / video output.

## Files

Settings are remembered in the normal Windows settings store. If something crashes, details go to `crash.log` in `%APPDATA%\CharCanvas` (set `CHARCANVAS_HOME` to move it). See `NOTICE.md` for licences.
