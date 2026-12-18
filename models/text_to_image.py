# Supplementary release: extracted/adapted from the supplied source snapshot.
# Packaging changes are documented in docs/CHANGES.md; see THIRD_PARTY_NOTICES.md.
"""
Text-to-image rendering utilities.
"""

from PIL import Image, ImageDraw, ImageFont
from typing import Any, Dict, List, Optional, Sequence, Tuple
from pathlib import Path
import unicodedata
import os
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Supply a local font with the character coverage required by your data.
_configured_font = os.environ.get("LAYER_FONT_PATH", "").strip()
if _configured_font and not Path(_configured_font).expanduser().is_file():
    raise FileNotFoundError("LAYER_FONT_PATH must point to an existing font file")
PROJECT_FONT_PATHS = [Path(_configured_font).expanduser()] if _configured_font else []
SYSTEM_FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]


def load_default_font(font_size: int) -> ImageFont.FreeTypeFont:
    """Load the explicit font, a system font, or the Pillow default for inspection."""
    for font_path in [*PROJECT_FONT_PATHS, *SYSTEM_FONT_PATHS]:
        try:
            return ImageFont.truetype(str(font_path), font_size)
        except Exception:
            continue
    return ImageFont.load_default()


def resolve_default_font_path() -> Optional[str]:
    for font_path in [*PROJECT_FONT_PATHS, *SYSTEM_FONT_PATHS]:
        if Path(font_path).is_file():
            return str(font_path)
    return None


class TextToImageRenderer:
    """
    Render text as a narrow single-line image with dynamic width.
    """

    def __init__(
        self,
        image_size: int = 512,
        font_size: int = 20,
        background_color: str = "white",
        text_color: str = "black",
        padding: int = 4,
        image_height: int = 32,
        add_thought_tokens: bool = True,
    ):
        self.font_size = font_size
        self.background_color = background_color
        self.text_color = text_color
        self.padding = padding
        self.image_height = image_height
        self.add_thought_tokens = add_thought_tokens

        # Load the font.
        self.font = self._load_font()

    def _load_font(self) -> ImageFont.FreeTypeFont:
        """Load a font by trying several paths."""
        return load_default_font(self.font_size)

    def render(self, text: str) -> Image.Image:
        """
        Render text as a narrow single-line image (dynamic width, default height of 32 px).

        Args:
            text: Text to render.

        Returns:
            PIL Image
        """
        # Add special tokens separated from the text by two spaces.
        if self.add_thought_tokens:
            text = f"<|begin_of_thought|>  {text}  <|end_of_thought|>"
        
        # Keep the text content for rendering on a single line.
        render_text = text
        # Optionally collapse consecutive spaces into a single space.
        # render_text = " ".join(render_text.split())
        
        # Create a temporary drawing context to measure text width.
        temp_img = Image.new("RGB", (1, 1))
        temp_draw = ImageDraw.Draw(temp_img)
        
        # Measure the actual text width.
        bbox = temp_draw.textbbox((0, 0), render_text, font=self.font)
        text_width = bbox[2] - bbox[0]
        
        # Compute the image dimensions (dynamic width, fixed configured height).
        image_width = text_width + 2 * self.padding
        
        # Create the image with the configured height.
        img = Image.new("RGB", (image_width, self.image_height), color=self.background_color)
        draw = ImageDraw.Draw(img)
        
        # Draw the prepared single-line text, vertically centered.
        y_position = (self.image_height - self.font_size) // 2
        draw.text((self.padding, y_position), render_text, fill=self.text_color, font=self.font)

        return img

    def _wrap_text(self, text: str, max_width: int, draw: ImageDraw) -> List[str]:
        """
        Wrap text automatically.

        Args:
            text: Input text.
            max_width: Maximum width in pixels.
            draw: ImageDraw object.

        Returns:
            List of wrapped text lines.
        """
        lines = []
        paragraphs = text.split("\n")

        for paragraph in paragraphs:
            if not paragraph.strip():
                lines.append("")  # Preserve empty lines.
                continue

            words = paragraph.split()
            current_line = ""

            for word in words:
                test_line = current_line + word + " " if current_line else word + " "
                bbox = draw.textbbox((0, 0), test_line, font=self.font)
                width = bbox[2] - bbox[0]

                if width <= max_width:
                    current_line = test_line
                else:
                    if current_line:
                        lines.append(current_line.rstrip())
                    current_line = word + " "

            if current_line:
                lines.append(current_line.rstrip())

        return lines

    def estimate_image_size(self, text: str) -> Tuple[int, int]:
        """
        Estimate image dimensions without rendering the image.

        Args:
            text: Text to measure.

        Returns:
            (width, height) in pixels, with the configured height (32 px by default).
        """
        # Add special tokens separated from the text by two spaces.
        if self.add_thought_tokens:
            text = f"<|begin_of_thought|>  {text}  <|end_of_thought|>"
        
        # Keep the text content for rendering on a single line.
        render_text = text
        # Optionally collapse consecutive spaces into a single space.
        # render_text = " ".join(render_text.split())
        
        # Create a temporary drawing context for measurement.
        temp_img = Image.new("RGB", (1, 1))
        draw = ImageDraw.Draw(temp_img)
        
        # Measure the text width.
        bbox = draw.textbbox((0, 0), render_text, font=self.font)
        text_width = bbox[2] - bbox[0]
        
        # Compute the image dimensions (dynamic width, fixed configured height).
        image_width = text_width + 2 * self.padding
        
        return image_width, self.image_height


class LayoutToImageRenderer:
    """Render OCR blocks back into a lightweight layout image.

    This renderer is intended for teacher-side visual supervision only. It takes
    OCR blocks with normalized bounding boxes and paints them onto a blank
    canvas, so layout is encoded through image geometry instead of noisy float
    coordinates in the text prompt.
    """

    def __init__(
        self,
        image_size: int = 1024,
        font_size: int = 16,
        background_color: str = "white",
        text_color: str = "black",
        box_color: str = "#bdbdbd",
        padding: int = 8,
        show_block_index: bool = False,
        max_blocks: int = 128,
    ):
        self.image_size = image_size
        self.font_size = font_size
        self.background_color = background_color
        self.text_color = text_color
        self.box_color = box_color
        self.padding = padding
        self.show_block_index = show_block_index
        self.max_blocks = max(1, int(max_blocks))
        self.font_path = resolve_default_font_path()
        self.font = self._load_font()

    def _load_font(self) -> ImageFont.FreeTypeFont:
        return load_default_font(self.font_size)

    @staticmethod
    def _safe_bbox(block: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
        bbox = block.get("bbox_norm") or block.get("bbox")
        if not bbox or len(bbox) < 4:
            return None
        try:
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        except Exception:
            return None
        if max(x1, y1, x2, y2) > 1.5:
            return None
        x1 = max(0.0, min(1.0, x1))
        y1 = max(0.0, min(1.0, y1))
        x2 = max(0.0, min(1.0, x2))
        y2 = max(0.0, min(1.0, y2))
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    @staticmethod
    def _trim_text(text: Any, max_chars: int = 32) -> str:
        value = str(text or "").strip().replace("\n", " ")
        if len(value) <= max_chars:
            return value
        return value[: max(0, max_chars - 3)].rstrip() + "..."

    @staticmethod
    def _numeric_kie_text(text: Any, max_chars: int = 32) -> str:
        value = unicodedata.normalize("NFKC", str(text or "")).strip().replace("\n", " ")
        keep_symbols = set("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
        keep_symbols.update("-_/.:,+#%()[]{}=*&@<>$¥￥ ")
        chars = []
        previous_space = False
        for char in value:
            keep = char in keep_symbols or char.isdigit()
            if not keep:
                continue
            if char.isspace():
                if previous_space:
                    continue
                previous_space = True
                chars.append(" ")
                continue
            previous_space = False
            chars.append(char)
        label = "".join(chars).strip()
        if len(label) <= max_chars:
            return label
        return label[: max(0, max_chars - 3)].rstrip() + "..."

    def render_blocks(
        self,
        ocr_blocks: Sequence[Dict[str, Any]],
        *,
        image_size: Optional[int] = None,
    ) -> Image.Image:
        size = int(image_size or self.image_size)
        canvas = Image.new("RGB", (size, size), color=self.background_color)
        draw = ImageDraw.Draw(canvas)

        for idx, block in enumerate(list(ocr_blocks)[: self.max_blocks]):
            safe_bbox = self._safe_bbox(block)
            if safe_bbox is None:
                continue
            x1, y1, x2, y2 = safe_bbox
            left = int(x1 * size)
            top = int(y1 * size)
            right = int(x2 * size)
            bottom = int(y2 * size)
            if right - left < 4 or bottom - top < 4:
                continue

            draw.rectangle(
                [left, top, right, bottom],
                outline=self.box_color,
                width=1,
            )

            label = self._trim_text(block.get("text", ""))
            if self.show_block_index:
                label = f"#{int(block.get('reading_order', idx)):03d} {label}"
            if not label:
                continue

            text_x = left + self.padding
            text_y = top + self.padding
            if text_y >= bottom - self.font_size:
                text_y = max(top, bottom - self.font_size - 1)

            clip_width = max(8, right - text_x - self.padding)
            if clip_width <= 8:
                continue

            while label:
                bbox = draw.textbbox((0, 0), label, font=self.font)
                width = bbox[2] - bbox[0]
                if width <= clip_width:
                    break
                label = label[:-4].rstrip() + "..."
                if len(label) <= 4:
                    break

            draw.text((text_x, text_y), label, fill=self.text_color, font=self.font)

        return canvas

    def render_blocks_full_text(
        self,
        ocr_blocks: Sequence[Dict[str, Any]],
        *,
        image_size: Optional[int] = None,
    ) -> Image.Image:
        size = int(image_size or self.image_size)
        canvas = Image.new("RGB", (size, size), color=self.background_color)
        draw = ImageDraw.Draw(canvas)
        line_height = max(
            self.font.getbbox("\u56fd")[3] - self.font.getbbox("\u56fd")[1],
            self.font_size,
        )

        for idx, block in enumerate(list(ocr_blocks)[: self.max_blocks]):
            safe_bbox = self._safe_bbox(block)
            if safe_bbox is None:
                continue
            x1, y1, x2, y2 = safe_bbox
            left = int(x1 * size)
            top = int(y1 * size)
            right = int(x2 * size)
            bottom = int(y2 * size)
            if right - left < 4 or bottom - top < 4:
                continue

            draw.rectangle([left, top, right, bottom], outline=self.box_color, width=1)

            label = str(block.get("text", "") or "").strip().replace("\n", " ")
            if self.show_block_index:
                label = f"#{int(block.get('reading_order', idx)):03d} {label}"
            if not label:
                continue

            text_x = left + self.padding
            text_y = top + self.padding
            max_width = max(8, right - left - 2 * self.padding)
            for line in self._wrap_label(label, draw, max_width):
                draw.text((text_x, text_y), line, fill=self.text_color, font=self.font)
                text_y += line_height + 1

        return canvas

    def render_blocks_numeric(
        self,
        ocr_blocks: Sequence[Dict[str, Any]],
        *,
        image_size: Optional[int] = None,
    ) -> Image.Image:
        size = int(image_size or self.image_size)
        canvas = Image.new("RGB", (size, size), color=self.background_color)
        draw = ImageDraw.Draw(canvas)

        for block in list(ocr_blocks)[: self.max_blocks]:
            safe_bbox = self._safe_bbox(block)
            if safe_bbox is None:
                continue
            x1, y1, x2, y2 = safe_bbox
            left = int(x1 * size)
            top = int(y1 * size)
            right = int(x2 * size)
            bottom = int(y2 * size)
            if right - left < 4 or bottom - top < 4:
                continue

            draw.rectangle([left, top, right, bottom], outline=self.box_color, width=1)

            label = self._numeric_kie_text(block.get("text", ""))
            if not label:
                continue

            text_x = left + self.padding
            text_y = top + self.padding
            if text_y >= bottom - self.font_size:
                text_y = max(top, bottom - self.font_size - 1)

            clip_width = max(8, right - text_x - self.padding)
            if clip_width <= 8:
                continue

            while label:
                bbox = draw.textbbox((0, 0), label, font=self.font)
                width = bbox[2] - bbox[0]
                if width <= clip_width:
                    break
                label = label[:-4].rstrip() + "..."
                if len(label) <= 4:
                    break

            draw.text((text_x, text_y), label, fill=self.text_color, font=self.font)

        return canvas

    @staticmethod
    def _scaled_canvas_size(original_size: Sequence[int], long_side: int) -> Tuple[int, int]:
        if not original_size or len(original_size) < 2:
            return int(long_side), int(long_side)
        width, height = int(original_size[0]), int(original_size[1])
        if width <= 0 or height <= 0:
            return int(long_side), int(long_side)
        scale = int(long_side) / max(width, height)
        return max(1, int(round(width * scale))), max(1, int(round(height * scale)))

    def _wrap_label(self, label: str, draw: ImageDraw.ImageDraw, max_width: int) -> List[str]:
        lines: List[str] = []
        current = ""
        for char in label:
            candidate = current + char
            bbox = draw.textbbox((0, 0), candidate, font=self.font)
            if bbox[2] - bbox[0] <= max_width or not current:
                current = candidate
                continue
            lines.append(current.rstrip())
            current = char.lstrip()
        if current:
            lines.append(current.rstrip())
        return lines

    def _load_sized_font(self, font_size: int) -> ImageFont.ImageFont:
        if self.font_path:
            try:
                return ImageFont.truetype(self.font_path, font_size)
            except Exception:
                pass
        return load_default_font(font_size)

    @staticmethod
    def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
        bbox = draw.textbbox((0, 0), text, font=font)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]

    @staticmethod
    def _wrap_label_with_font(
        label: str,
        draw: ImageDraw.ImageDraw,
        font: ImageFont.ImageFont,
        max_width: int,
    ) -> List[str]:
        lines: List[str] = []
        current = ""
        for char in label:
            candidate = current + char
            bbox = draw.textbbox((0, 0), candidate, font=font)
            if bbox[2] - bbox[0] <= max_width or not current:
                current = candidate
                continue
            lines.append(current.rstrip())
            current = char.lstrip()
        if current:
            lines.append(current.rstrip())
        return lines

    def _fit_adaptive_label(
        self,
        label: str,
        draw: ImageDraw.ImageDraw,
        box_width: int,
        box_height: int,
        *,
        max_font_size: Optional[int] = None,
        min_font_size: int = 8,
        line_spacing: int = 1,
    ) -> Tuple[ImageFont.ImageFont, List[str], int]:
        max_font_size = int(max_font_size or self.font_size)
        max_font_size = max(max_font_size, min_font_size)
        available_width = max(4, box_width)
        available_height = max(4, box_height)

        best_font = self._load_sized_font(min_font_size)
        best_lines = [label]
        best_line_height = max(min_font_size, 1)
        for size in range(max_font_size, min_font_size - 1, -1):
            font = self._load_sized_font(size)
            line_height = max(
                self._text_size(draw, "\u56fd", font)[1],
                size,
            )
            text_width, _ = self._text_size(draw, label, font)
            if text_width <= available_width and line_height <= available_height:
                return font, [label], line_height

            lines = self._wrap_label_with_font(label, draw, font, available_width)
            total_height = len(lines) * line_height + max(0, len(lines) - 1) * line_spacing
            if total_height <= available_height:
                return font, lines, line_height

            if size == min_font_size:
                best_font, best_lines, best_line_height = font, lines, line_height

        return best_font, best_lines, best_line_height

    def render_blocks_aspect(
        self,
        ocr_blocks: Sequence[Dict[str, Any]],
        *,
        original_size: Sequence[int],
        long_side: Optional[int] = None,
    ) -> Image.Image:
        """Render OCR blocks on a white canvas preserving original aspect ratio.

        This is intended for the aspect-ratio visual layout teacher: no block
        indices and no ellipsis truncation. Text wraps inside each OCR bbox and
        may overflow vertically when the bbox is too short.
        """
        width, height = self._scaled_canvas_size(original_size, int(long_side or self.image_size))
        canvas = Image.new("RGB", (width, height), color=self.background_color)
        draw = ImageDraw.Draw(canvas)
        line_height = max(
            self.font.getbbox("\u56fd")[3] - self.font.getbbox("\u56fd")[1],
            self.font_size,
        )

        for block in list(ocr_blocks)[: self.max_blocks]:
            safe_bbox = self._safe_bbox(block)
            if safe_bbox is None:
                continue
            x1, y1, x2, y2 = safe_bbox
            left = int(x1 * width)
            top = int(y1 * height)
            right = int(x2 * width)
            bottom = int(y2 * height)
            if right - left < 2 or bottom - top < 2:
                continue

            draw.rectangle([left, top, right, bottom], outline=self.box_color, width=1)

            label = str(block.get("text", "") or "").strip().replace("\n", " ")
            if not label:
                continue

            text_x = left + self.padding
            text_y = top + self.padding
            max_width = max(8, right - left - 2 * self.padding)
            lines = self._wrap_label(label, draw, max_width)
            for line in lines:
                draw.text((text_x, text_y), line, fill=self.text_color, font=self.font)
                text_y += line_height + 1

        return canvas

    def render_blocks_aspect_numeric(
        self,
        ocr_blocks: Sequence[Dict[str, Any]],
        *,
        original_size: Sequence[int],
        long_side: Optional[int] = None,
    ) -> Image.Image:
        """Aspect-ratio layout render with KIE-friendly token compression.

        It always draws OCR boxes, but text is reduced to digits, ASCII letters,
        and value-like symbols. Chinese field text is represented by geometry
        only, which keeps the teacher focused on layout plus copy-critical
        values instead of dense full-page OCR glyphs.
        """
        width, height = self._scaled_canvas_size(original_size, int(long_side or self.image_size))
        canvas = Image.new("RGB", (width, height), color=self.background_color)
        draw = ImageDraw.Draw(canvas)
        line_height = max(
            self.font.getbbox("0")[3] - self.font.getbbox("0")[1],
            self.font_size,
        )

        for block in list(ocr_blocks)[: self.max_blocks]:
            safe_bbox = self._safe_bbox(block)
            if safe_bbox is None:
                continue
            x1, y1, x2, y2 = safe_bbox
            left = int(x1 * width)
            top = int(y1 * height)
            right = int(x2 * width)
            bottom = int(y2 * height)
            if right - left < 2 or bottom - top < 2:
                continue

            draw.rectangle([left, top, right, bottom], outline=self.box_color, width=1)

            label = self._numeric_kie_text(block.get("text", ""))
            if not label:
                continue

            text_x = left + self.padding
            text_y = top + self.padding
            max_width = max(8, right - left - 2 * self.padding)
            lines = self._wrap_label(label, draw, max_width)
            for line in lines:
                if text_y > bottom:
                    break
                draw.text((text_x, text_y), line, fill=self.text_color, font=self.font)
                text_y += line_height + 1

        return canvas

    def render_blocks_aspect_adaptive_font(
        self,
        ocr_blocks: Sequence[Dict[str, Any]],
        *,
        original_size: Sequence[int],
        long_side: Optional[int] = None,
        min_font_size: int = 8,
    ) -> Image.Image:
        """Aspect-ratio layout render with per-block adaptive font size.

        This mode is separate from render_blocks_aspect so existing experiments
        remain unchanged. It tries to keep short value text on one line and
        shrinks font size before wrapping, reducing overlap in dense areas.
        """
        width, height = self._scaled_canvas_size(original_size, int(long_side or self.image_size))
        canvas = Image.new("RGB", (width, height), color=self.background_color)
        draw = ImageDraw.Draw(canvas)

        for block in list(ocr_blocks)[: self.max_blocks]:
            safe_bbox = self._safe_bbox(block)
            if safe_bbox is None:
                continue
            x1, y1, x2, y2 = safe_bbox
            left = int(x1 * width)
            top = int(y1 * height)
            right = int(x2 * width)
            bottom = int(y2 * height)
            if right - left < 2 or bottom - top < 2:
                continue

            draw.rectangle([left, top, right, bottom], outline=self.box_color, width=1)

            label = str(block.get("text", "") or "").strip().replace("\n", " ")
            if not label:
                continue

            box_width = max(4, right - left - 2 * self.padding)
            box_height = max(4, bottom - top - 2 * self.padding)
            font, lines, line_height = self._fit_adaptive_label(
                label,
                draw,
                box_width,
                box_height,
                max_font_size=self.font_size,
                min_font_size=min_font_size,
            )
            text_x = left + self.padding
            text_y = top + self.padding
            for line in lines:
                draw.text((text_x, text_y), line, fill=self.text_color, font=font)
                text_y += line_height + 1

        return canvas
