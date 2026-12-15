# This file turns predicted runway corners into useful geometry and scores.
# It also draws a few labeled examples and a compact overview image.

import math

import torch
from PIL import Image, ImageDraw

from scripts.lard_scale_data import CORNERS


POLYGON = (0, 1, 3, 2, 0)


def describe(errors):
    if not errors:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p90": None,
        }

    data = torch.tensor(errors, dtype=torch.float64)
    return {
        "count": len(errors),
        "mean": data.mean().item(),
        "median": data.quantile(0.5).item(),
        "p90": data.quantile(0.9).item(),
    }


def alignment(points, width, height):
    if not all(
        math.isfinite(x)
        and math.isfinite(y)
        and 0 <= x < width
        and 0 <= y < height
        for x, y in points
    ):
        return None

    tl, tr, bl, br = points
    if tl[0] >= tr[0] or bl[0] >= br[0]:
        return None

    ring = [tl, tr, br, bl] * 2
    for a, b, c in zip(ring[:4], ring[1:], ring[2:]):
        turn = (
            (b[0] - a[0]) * (c[1] - b[1])
            - (b[1] - a[1]) * (c[0] - b[0])
        )
        if turn <= 0:
            return None

    far = [(a + b) / 2 for a, b in zip(tl, tr)]
    near = [(a + b) / 2 for a, b in zip(bl, br)]
    up = near[1] - far[1]
    if up <= 0:
        return None

    return {
        "far_px": far,
        "near_px": near,
        "offset_px": near[0] - width / 2,
        "heading_deg": math.degrees(
            math.atan2(far[0] - near[0], up)
        ),
    }


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def frame_result(row, points):
    width, height = row["width"], row["height"]
    pred = [[x * width, y * height] for x, y in points]
    labels, visible = row["corners_px"], row["visible"]

    errors = [
        distance(predicted, truth) if valid else None
        for predicted, truth, valid in zip(pred, labels, visible)
    ]

    target = alignment(labels, width, height) if all(visible) else None
    estimate = alignment(pred, width, height)
    offset, angle, endpoint = None, None, None

    if target is not None and estimate is not None:
        offset = abs(
            estimate["offset_px"] - target["offset_px"]
        )
        angle = abs(
            (
                estimate["heading_deg"]
                - target["heading_deg"]
                + 180
            )
            % 360
            - 180
        )
        endpoint = sum(
            distance(estimate[key], target[key])
            for key in ("far_px", "near_px")
        ) / 2

    return {
        "image": row["image"],
        "source_split": row["source_split"],
        "row": row["row"],
        "airport": row["airport"],
        "width": width,
        "height": height,
        "visible": visible,
        "truth_px": labels,
        "pred_px": pred,
        "corner_error_px": errors,
        "truth_alignment": target,
        "pred_alignment": estimate,
        "offset_error_px": offset,
        "heading_error_deg": angle,
        "endpoint_error_px": endpoint,
    }


def summarize(frames):
    def aggregate(rows):
        def values(key):
            return [
                row[key]
                for row in rows
                if row[key] is not None
            ]

        return {
            "frames": len(rows),
            "visible_corners": sum(
                sum(row["visible"]) for row in rows
            ),
            "corner_px": describe(
                [
                    error
                    for row in rows
                    for error in row["corner_error_px"]
                    if error is not None
                ]
            ),
            "per_corner_px": {
                key: describe(
                    [
                        row["corner_error_px"][i]
                        for row in rows
                        if row["visible"][i]
                    ]
                )
                for i, key in enumerate(CORNERS)
            },
            "alignment_target_valid": len(values("truth_alignment")),
            "alignment_prediction_valid": len(values("pred_alignment")),
            "offset_px": describe(values("offset_error_px")),
            "heading_deg": describe(values("heading_error_deg")),
            "centerline_endpoint_px": describe(
                values("endpoint_error_px")
            ),
        }

    result = aggregate(frames)
    airports = sorted(
        {row["airport"] for row in frames}
    )
    groups = {
        airport: aggregate(
            [
                row
                for row in frames
                if row["airport"] == airport
            ]
        )
        for airport in airports
    }

    result["by_airport"] = groups
    result["airport_macro"] = {}

    for key in (
        "corner_px",
        "offset_px",
        "heading_deg",
        "centerline_endpoint_px",
    ):
        means = [
            group[key]["mean"]
            for group in groups.values()
            if group[key]["count"]
        ]
        result["airport_macro"][key] = {
            "airports": len(means),
            "mean": sum(means) / len(means) if means else None,
        }

    return result


def evaluate(dataset, predictions):
    frames = [
        frame_result(row, points)
        for row, points in zip(
            dataset.rows,
            predictions.tolist(),
            strict=True,
        )
    ]
    return summarize(frames), frames


def draw_examples(dataset, rows, output):
    def mean_error(index):
        values = [
            error
            for error in rows[index]["corner_error_px"]
            if error is not None
        ]
        return sum(values) / len(values) if values else -1

    airports = sorted(
        {row["airport"] for row in rows}
    )
    indices = [
        (
            airport,
            next(
                i
                for i, row in enumerate(rows)
                if row["airport"] == airport
            ),
        )
        for airport in airports
    ]
    indices += [
        (
            "best",
            min(
                (
                    i
                    for i in range(len(rows))
                    if mean_error(i) >= 0
                ),
                key=mean_error,
            ),
        ),
        (
            "worst",
            max(
                range(len(rows)),
                key=mean_error,
            ),
        ),
    ]

    invalid = [
        i
        for i, row in enumerate(rows)
        if row["truth_alignment"]
        and not row["pred_alignment"]
    ]
    if invalid:
        indices.append(("invalid", invalid[0]))

    panels = []
    for label, i in indices:
        row = rows[i]
        image = dataset.image(i)
        draw = ImageDraw.Draw(image)

        draw.line(
            (
                image.width / 2,
                0,
                image.width / 2,
                image.height,
            ),
            fill="white",
            width=1,
        )

        for points, mask, info, color in (
            (
                row["truth_px"],
                row["visible"],
                row["truth_alignment"],
                "lime",
            ),
            (
                row["pred_px"],
                [True] * 4,
                row["pred_alignment"],
                "orangered",
            ),
        ):
            if all(mask):
                polygon = [
                    tuple(points[j])
                    for j in POLYGON
                ]
                draw.line(polygon, fill=color, width=3)

            for j, ((x, y), valid) in enumerate(
                zip(
                    [point or (0, 0) for point in points],
                    mask,
                )
            ):
                if valid:
                    draw.ellipse(
                        (x - 3, y - 3, x + 3, y + 3),
                        outline=color,
                        width=2,
                    )
                    draw.text(
                        (x + 4, y - 10),
                        CORNERS[j],
                        fill=color,
                        stroke_width=1,
                        stroke_fill="black",
                    )

            if info:
                x, y = info["near_px"]
                draw.line(
                    [
                        tuple(info["near_px"]),
                        tuple(info["far_px"]),
                    ],
                    fill=color,
                    width=2,
                )
                draw.line(
                    (x, y, image.width / 2, y),
                    fill=color,
                    width=1,
                )

        title = (
            f"{label} | {row['airport']} | {row['image']} "
            f"| corner MAE {mean_error(i):.1f} px"
        )
        if row["pred_alignment"] is None:
            status = "invalid predicted alignment"
        else:
            status = "predicted alignment available"

        legend = "lime: truth | red: prediction | white: frame center"
        draw.rectangle(
            (0, 0, min(image.width, 470), 52),
            fill="black",
        )
        draw.text(
            (7, 6),
            title + "\n" + legend + "\n" + status,
            fill="white",
        )
        image.save(output / f"test-{label}-{row['row']}.png")
        panels.append((title, image))

    thumb = 384
    sheet = Image.new(
        "RGB",
        (
            thumb * 2,
            (thumb + 22) * math.ceil(len(panels) / 2),
        ),
    )
    labels = ImageDraw.Draw(sheet)

    for i, (title, image) in enumerate(panels):
        x = (i % 2) * thumb
        y = (i // 2) * (thumb + 22)
        labels.text((x + 4, y + 3), title, fill="white")
        sheet.paste(
            image.resize(
                (thumb, thumb),
                Image.Resampling.LANCZOS,
            ),
            (x, y + 22),
        )

    sheet.save(output / "test-overview.png")
