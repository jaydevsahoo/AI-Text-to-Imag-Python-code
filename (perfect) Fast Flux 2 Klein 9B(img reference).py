# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "accelerate==1.16.0",
#     "diffusers==0.43.0",
#     "huggingface-hub==2.5.0",
#     "numpy==2.5.5",
#     "torch==2.15.0",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    # Install dependencies if needed:
    # !pip install -q diffusers transformers accelerate huggingface_hub
    import base64
    import io
    import os
    import marimo as mo
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFilter, ImageOps
    from diffusers import Flux2KleinPipeline
    from huggingface_hub import login

    return (
        Flux2KleinPipeline,
        Image,
        ImageDraw,
        ImageFilter,
        ImageOps,
        base64,
        io,
        login,
        mo,
        os,
        torch,
    )


@app.cell
def _(mo, os):
    # Masked password input so HF_TOKEN is never stored in notebook source code
    token_input = mo.ui.text(
        value=os.environ.get("HF_TOKEN", ""),
        placeholder="hf_...",
        kind="password",
        label="Hugging Face Token (kept in session memory only)",
        full_width=True,
    )
    token_input
    return (token_input,)


@app.cell
def _(Flux2KleinPipeline, login, mo, token_input, torch):
    hf_token = (token_input.value or "").strip()
    mo.stop(
        not hf_token,
        mo.callout("Paste your Hugging Face token above and press Enter to load FLUX.2-klein-9B.", kind="info"),
    )

    login(token=hf_token)

    MODEL_ID = "black-forest-labs/FLUX.2-klein-9B"

    # Load FLUX.2-klein-9B in full bfloat16 (~22 GB VRAM on 95 GB Blackwell)
    pipe = Flux2KleinPipeline.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        token=hf_token,
    ).to("cuda")

    mo.callout("FLUX.2-klein-9B loaded into Blackwell VRAM. Ready to generate.", kind="success")
    return (pipe,)


@app.cell
def _(mo):
    # Native 1K and Native 2K dimensions (all divisible by 16)
    ASPECT_RATIOS = {
        "Match Reference Image (Auto)": None,
        "1:1 (Square)": {"1k": (1024, 1024), "2k": (2048, 2048)},
        "16:9 (Widescreen)": {"1k": (1280, 720), "2k": (2560, 1440)},
        "9:16 (Vertical/Reels)": {"1k": (720, 1280), "2k": (1440, 2560)},
        "4:3 (Standard)": {"1k": (1024, 768), "2k": (2048, 1536)},
        "3:4 (Portrait)": {"1k": (768, 1024), "2k": (1536, 2048)},
        "21:9 (Cinematic)": {"1k": (1344, 576), "2k": (2688, 1152)},
    }

    RES_MODES = [
        "1K (Native Fast)",
        "2K (Native High-Res)",
        "4K (2K Native + Tiled FLUX.2 Refine)",
    ]

    DEFAULT_NEG_PROMPT = (
        "blurry, low quality, distorted anatomy, extra limbs, watermark, "
        "signature, text artifacts, oversaturated, plastic skin, jpeg artifacts"
    )

    ref_upload = mo.ui.file(
        filetypes=[".png", ".jpg", ".jpeg", ".webp"],
        multiple=False,
        kind="area",
        label="Optional Reference Image (Upload to Edit / Restyle; leave empty for Text-to-Image)",
    )
    prompt = mo.ui.text_area(
        label="Prompt / Edit Instruction",
        placeholder="Text-to-Image: 'Cinematic portrait in Tokyo rain...' | Edit: 'Change jacket to red leather, golden hour lighting...'",
        full_width=True,
    )
    neg_prompt = mo.ui.text_area(
        label="Negative Prompt",
        value=DEFAULT_NEG_PROMPT,
        full_width=True,
    )
    ar_choice = mo.ui.dropdown(
        options=list(ASPECT_RATIOS.keys()),
        value="16:9 (Widescreen)",
        label="Aspect Ratio",
    )
    res_choice = mo.ui.radio(
        options=RES_MODES,
        value="2K (Native High-Res)",
        label="Output Resolution",
    )
    steps = mo.ui.slider(1, 12, value=4, step=1, label="Steps (4 = Fast Distilled)")
    seed = mo.ui.number(value=-1, step=1, label="Seed (-1 = Random)")
    run_btn = mo.ui.run_button(label="Generate Image", kind="success")

    mo.vstack([
        mo.md("## FLUX.2 [klein] 9B — Private Native 2K / 4K Studio"),
        ref_upload,
        prompt,
        neg_prompt,
        mo.hstack([ar_choice, res_choice], justify="start", gap=2),
        mo.hstack([steps, seed], justify="start", gap=2),
        run_btn,
    ])
    return (
        ASPECT_RATIOS,
        ar_choice,
        neg_prompt,
        prompt,
        ref_upload,
        res_choice,
        run_btn,
        seed,
        steps,
    )


@app.cell(hide_code=True)
def _(
    ASPECT_RATIOS,
    Image,
    ImageDraw,
    ImageFilter,
    ImageOps,
    ar_choice,
    base64,
    io,
    mo,
    neg_prompt,
    pipe,
    prompt,
    ref_upload,
    res_choice,
    run_btn,
    seed,
    steps,
    torch,
):
    mo.stop(not run_btn.value, mo.md("Enter a prompt above and click **Generate Image**."))

    prompt_text = (prompt.value or "").strip()
    neg_text = (neg_prompt.value or "").strip()
    mo.stop(not prompt_text, mo.callout("Please enter a prompt.", kind="warn"))

    mode = res_choice.value
    tier = "1k" if mode.startswith("1K") else "2k"

    # Check if a reference image was uploaded
    has_ref = bool(ref_upload.value)
    ref_img = None
    if has_ref:
        ref_bytes = ref_upload.value[0].contents
        ref_img = ImageOps.exif_transpose(Image.open(io.BytesIO(ref_bytes))).convert("RGB")

    # Resolve target 1K or 2K dimensions (divisible by 16)
    ar_spec = ASPECT_RATIOS[ar_choice.value]
    if ar_spec is None:
        if ref_img is not None:
            # Auto-match reference aspect ratio to ~1 MP (1K) or ~3.7 MP (2K), snapped to multiples of 16
            target_pixels = (1024 * 1024) if tier == "1k" else (2560 * 1440)
            ratio = ref_img.width / ref_img.height
            gen_h = max(256, int(round((target_pixels / ratio) ** 0.5 / 16)) * 16)
            gen_w = max(256, int(round((gen_h * ratio) / 16)) * 16)
        else:
            # Fallback to 16:9 if Auto is selected without a reference image
            gen_w, gen_h = (1280, 720) if tier == "1k" else (2560, 1440)
    else:
        gen_w, gen_h = ar_spec[tier]

    if ref_img is not None:
        # Center-crop & resize cleanly to target dimensions without stretching
        ref_img = ImageOps.fit(ref_img, (gen_w, gen_h), method=Image.Resampling.LANCZOS)

    current_seed = int(seed.value) if seed.value is not None else -1
    if current_seed == -1:
        current_seed = torch.randint(0, 2**32 - 1, (1,)).item()

    final_prompt = prompt_text
    if neg_text:
        final_prompt = f"{final_prompt}. Strictly avoid: {neg_text}."

    def create_feather_mask(tile_w, tile_h, overlap):
        """Smooth feathered alpha mask so overlapping 4K tiles blend seamlessly."""
        mask = Image.new("L", (tile_w, tile_h), 0)
        draw = ImageDraw.Draw(mask)
        pad = overlap // 2
        draw.rectangle([pad, pad, tile_w - pad, tile_h - pad], fill=255)
        return mask.filter(ImageFilter.GaussianBlur(radius=overlap // 3))

    def tiled_flux_refine(base_2k_img, prompt_str, base_seed, tile_size=1024, overlap=256):
        """Upscale 2K -> 4K cleanly, then synthesize real micro-detail per tile with FLUX.2-klein."""
        target_w = base_2k_img.width * 2
        target_h = base_2k_img.height * 2
        canvas = base_2k_img.resize((target_w, target_h), Image.Resampling.LANCZOS).convert("RGBA")

        stride = tile_size - overlap
        xs = list(range(0, max(1, target_w - tile_size + 1), stride))
        if xs[-1] + tile_size < target_w:
            xs.append(target_w - tile_size)

        ys = list(range(0, max(1, target_h - tile_size + 1), stride))
        if ys[-1] + tile_size < target_h:
            ys.append(target_h - tile_size)

        feather = create_feather_mask(tile_size, tile_size, overlap)
        refine_prompt = (
            f"Enhance micro-details, natural skin pores, fine textures, and crisp photographic sharpness "
            f"while preserving exact composition, colors, and lighting: {prompt_str}"
        )

        tile_idx = 0
        for y in ys:
            for x in xs:
                crop = canvas.crop((x, y, x + tile_size, y + tile_size)).convert("RGB")
                tile_gen = torch.Generator(device="cuda").manual_seed(base_seed + tile_idx + 1)

                with torch.inference_mode():
                    refined_tile = pipe(
                        image=crop,
                        prompt=refine_prompt,
                        width=tile_size,
                        height=tile_size,
                        num_inference_steps=2,
                        guidance_scale=1.0,
                        generator=tile_gen,
                    ).images[0].convert("RGBA")

                tile_mask = Image.new("L", (tile_size, tile_size), 255)
                if x > 0 or y > 0 or (x + tile_size < target_w) or (y + tile_size < target_h):
                    tile_mask = feather.copy()
                    draw = ImageDraw.Draw(tile_mask)
                    pad = overlap // 2
                    if x == 0:
                        draw.rectangle([0, 0, pad, tile_size], fill=255)
                    if y == 0:
                        draw.rectangle([0, 0, tile_size, pad], fill=255)
                    if x + tile_size >= target_w:
                        draw.rectangle([tile_size - pad, 0, tile_size, tile_size], fill=255)
                    if y + tile_size >= target_h:
                        draw.rectangle([0, tile_size - pad, tile_size, tile_size], fill=255)

                refined_tile.putalpha(tile_mask)
                canvas.alpha_composite(refined_tile, dest=(x, y))
                tile_idx += 1

        return canvas.convert("RGB")

    # Stage 1: Native 1K or Native 2K generation (Text-to-Image or Reference Edit)
    generator = torch.Generator(device="cuda").manual_seed(current_seed)
    pipe_kwargs = dict(
        prompt=final_prompt,
        width=gen_w,
        height=gen_h,
        num_inference_steps=int(steps.value),
        guidance_scale=1.0,
        generator=generator,
    )
    if ref_img is not None:
        pipe_kwargs["image"] = ref_img

    with torch.inference_mode():
        image = pipe(**pipe_kwargs).images[0]

    # Stage 2: Optional 4K Tiled Diffusion Refinement
    if mode.startswith("4K"):
        image = tiled_flux_refine(image, final_prompt, current_seed)

    # Encode PNG into memory buffer
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    # 1. Lossless PNG download button
    download_btn = mo.download(
        data=png_bytes,
        filename=f"flux2_{current_seed}_{image.width}x{image.height}.png",
        mimetype="image/png",
        label="Download Lossless PNG",
    )

    # 2. Sandboxed iframe Blob button (opens full-res PNG in a new browser tab)
    b64_png = base64.b64encode(png_bytes).decode("utf-8")
    open_tab_btn = mo.iframe(
        f"""
        <!DOCTYPE html>
        <html>
        <body style="margin:0; display:flex; align-items:center; background:transparent;">
            <button id="openBtn" style="
                padding: 7px 14px;
                border: 1px solid #d1d5db;
                border-radius: 6px;
                background: #ffffff;
                color: #111827;
                font-family: system-ui, sans-serif;
                font-size: 14px;
                font-weight: 500;
                cursor: pointer;
            ">Open in New Tab ↗</button>
            <script>
                document.getElementById('openBtn').onclick = () => {{
                    const byteChars = atob('{b64_png}');
                    const bytes = new Uint8Array(byteChars.length);
                    for (let i = 0; i < byteChars.length; i++) {{
                        bytes[i] = byteChars.charCodeAt(i);
                    }}
                    const blob = new Blob([bytes], {{ type: 'image/png' }});
                    const url = URL.createObjectURL(blob);
                    window.open(url, '_blank');
                }};
            </script>
        </body>
        </html>
        """,
        width="175px",
        height="40px",
    )

    pipeline_mode = "Ref Edit" if ref_img is not None else "Text-to-Img"
    info = f"**{pipeline_mode} ({mode.split()[0]}):** `{image.width}x{image.height}px` | **Seed:** `{current_seed}`"
    mo.callout(
        mo.hstack(
            [mo.md(info), mo.hstack([open_tab_btn, download_btn], gap=1, align="center")],
            justify="space-between",
            align="center",
        ),
        kind="success",
    )
    return


if __name__ == "__main__":
    app.run()
