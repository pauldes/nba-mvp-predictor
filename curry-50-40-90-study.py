import datetime

from PIL import Image, ImageDraw, ImageFont
from matplotlib import pyplot
from matplotlib.font_manager import FontProperties
from matplotlib.offsetbox import AnnotationBbox, HPacker, OffsetImage, TextArea, VPacker
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy
from scipy import stats
import seaborn

BLUE = "#3478bd"
YELLOW = "#f3bb4a"
YELLOW_TEXT = "#c98f16"
MUTED = "#999999"
GRID = "#ececec"
WATERMARK = "#666666"
TITLE_X = 0.02
BOLD_FONT = FontProperties(fname="/System/Library/Fonts/Supplemental/Verdana Bold.ttf")
REG_FONT = FontProperties(fname="/System/Library/Fonts/Supplemental/Verdana.ttf")

# Stephen Curry regular seasons since 2015-16: (season, gp, fg_pct, three_pt_rate, is_50_40_90)
CURRY_PAST = [
    ("2015-16", 79, 50.4, 55.4, True),
    ("2016-17", 79, 46.8, 54.7, False),
    ("2017-18", 51, 49.5, 58.0, False),
    ("2018-19", 69, 47.2, 60.4, False),
    ("2019-20",  5, 40.2, 59.8, False),
    ("2020-21", 63, 48.2, 58.7, False),
    ("2021-22", 64, 43.7, 61.3, False),
    ("2022-23", 56, 49.3, 56.4, False),
    ("2023-24", 74, 45.0, 60.6, False),
    ("2024-25", 70, 44.8, 62.3, False),
    ("2025-26", 43, 46.8, 60.6, False),
]
CURRY_CURRENT = ("2026-27\n(13 GP)", 13, 51.9, 59.9)

# All 14 official NBA 50-40-90 seasons: (label, 3PA, FGA, is_curry)
CLUB_SEASONS = [
    ("Larry Bird '87",      225, 1497, False),
    ("Larry Bird '88",      237, 1672, False),
    ("Mark Price '89",      211, 1006, False),
    ("Reggie Miller '94",   292, 1042, False),
    ("Steve Nash '06",      342, 1056, False),
    ("Dirk Nowitzki '07",   173, 1341, False),
    ("Steve Nash '08",      381,  962, False),
    ("Steve Nash '09",      246,  851, False),
    ("Steve Nash '10",      291,  985, False),
    ("Kevin Durant '13",    334, 1433, False),
    ("Stephen Curry '16",   886, 1598, True),
    ("Malcolm Brogdon '19", 244,  748, False),
    ("Kyrie Irving '21",    378, 1086, False),
    ("Kevin Durant '23",    230,  862, False),
]


def render_emoji(char: str, px: int = 96) -> numpy.ndarray:
    font = ImageFont.truetype("/System/Library/Fonts/Apple Color Emoji.ttc", px)
    img = Image.new("RGBA", (px + 24, px + 24), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.text((12, 12), char, font=font, embedded_color=True)
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
    return numpy.asarray(img)


def add_trophy_label(ax, trophy_img: numpy.ndarray, xy: tuple, xybox: tuple, line1: str, line2: str) -> None:
    icon = OffsetImage(trophy_img, zoom=0.17)
    t1 = TextArea(line1, textprops=dict(color=YELLOW_TEXT, fontproperties=BOLD_FONT, fontsize=12.5))
    t2 = TextArea(line2, textprops=dict(color=YELLOW_TEXT, fontproperties=BOLD_FONT, fontsize=12))
    row = HPacker(children=[icon, t1], align="center", pad=0, sep=4)
    box = VPacker(children=[row, t2], align="center", pad=0, sep=1)
    ab = AnnotationBbox(
        box,
        xy=xy,
        xybox=xybox,
        xycoords="data",
        boxcoords="offset points",
        box_alignment=(0.5, 0.0),
        frameon=False,
        pad=0,
        zorder=7,
    )
    ax.add_artist(ab)


def fit_wls(x: numpy.ndarray, y: numpy.ndarray, weights: numpy.ndarray):
    n = len(x)
    wn = weights * (n / weights.sum())
    slope, intercept = numpy.polyfit(x, y, 1, w=numpy.sqrt(wn))
    residuals = y - (slope * x + intercept)
    s2 = numpy.sum(wn * residuals**2) / (n - 2)
    mx = numpy.average(x, weights=wn)
    sxx = numpy.sum(wn * (x - mx) ** 2)
    t_crit = stats.t.ppf(0.975, df=n - 2)
    return slope, intercept, s2, mx, sxx, n, t_crit


def plot_curry_fg_vs_3p_rate(output_path: str) -> None:
    today = f"{datetime.date.today():%b %-d, %Y}"
    trophy_img = render_emoji("🏆")

    all_x = numpy.array([s[3] for s in CURRY_PAST] + [CURRY_CURRENT[3]])
    all_y = numpy.array([s[2] for s in CURRY_PAST] + [CURRY_CURRENT[2]])
    all_gp = numpy.array([s[1] for s in CURRY_PAST] + [CURRY_CURRENT[1]], dtype=float)
    slope, intercept, s2, mx, sxx, n, t_crit = fit_wls(all_x, all_y, all_gp)

    scale = 4.4
    seaborn.set_theme(style="white", font="Verdana")
    fig, ax = pyplot.subplots(figsize=(10, 9), facecolor="white")
    ax.set_facecolor("white")

    ax.axhline(50, color=MUTED, linestyle=":", linewidth=1.4, zorder=1)
    ax.text(62.9, 50.14, "50% FG", fontsize=12, color=MUTED, ha="right", va="bottom")

    tx = numpy.linspace(54.0, 63.0, 120)
    ty = slope * tx + intercept
    se = numpy.sqrt(s2 * (1.0 / n + (tx - mx) ** 2 / sxx))
    ci = t_crit * se
    ax.fill_between(tx, ty - ci, ty + ci, color=BLUE, alpha=0.12, linewidth=0, zorder=1.5)
    ax.plot(tx, ty, color=BLUE, linestyle="--", linewidth=2.1, alpha=0.65, zorder=2)

    below = [s for s in CURRY_PAST if not s[4]]
    above = [s for s in CURRY_PAST if s[4]][0]
    ax.scatter(
        [s[3] for s in below],
        [s[2] for s in below],
        s=[s[1] * scale for s in below],
        color=BLUE,
        zorder=3,
    )
    ax.scatter([above[3]], [above[2]], s=above[1] * scale, color=YELLOW, zorder=4)
    ax.scatter(
        [CURRY_CURRENT[3]],
        [CURRY_CURRENT[2]],
        s=CURRY_CURRENT[1] * scale,
        facecolors="white",
        edgecolors=YELLOW,
        linewidths=2.6,
        zorder=6,
    )

    offsets = {
        "2016-17": ((0, -18), "center", "top"),
        "2017-18": ((14, 0), "left", "center"),
        "2018-19": ((14, 5), "left", "bottom"),
        "2019-20": ((10, 0), "left", "center"),
        "2020-21": ((-14, 0), "right", "center"),
        "2021-22": ((0, -16), "center", "top"),
        "2022-23": ((13, 0), "left", "center"),
        "2023-24": ((-14, 0), "right", "center"),
        "2024-25": ((0, -18), "center", "top"),
        "2025-26": ((12, -5), "left", "top"),
    }
    for season, gp, fg, r3, is_club in CURRY_PAST:
        if is_club:
            add_trophy_label(ax, trophy_img, (r3, fg), (0, 16), season, "(50-40-90)")
            continue
        offset, ha, va = offsets[season]
        label = f"{season} ({gp} GP)" if gp < 20 else season
        ax.annotate(
            label,
            xy=(r3, fg),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=11 if gp < 20 else 11.5,
            color=BLUE,
            zorder=6,
        )

    ax.annotate(
        CURRY_CURRENT[0],
        xy=(CURRY_CURRENT[3], CURRY_CURRENT[2]),
        xytext=(0, 11),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=12,
        fontproperties=REG_FONT,
        color=YELLOW_TEXT,
        zorder=7,
    )

    fig.text(
        TITLE_X,
        0.97,
        "To hit 50% FG again, Stephen Curry\njust has to shoot fewer threes",
        fontproperties=BOLD_FONT,
        fontsize=26,
        ha="left",
        va="top",
    )
    fig.text(
        TITLE_X,
        0.865,
        f"All Curry seasons since 2015-16. Size & trend weighted by GP. As of {today}.",
        fontsize=13,
        color=MUTED,
        ha="left",
        va="top",
    )

    ax.set_xlabel("3P attempt rate", fontsize=18, labelpad=10)
    ax.set_ylabel("Field goal percentage", fontsize=18, labelpad=10)
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlim(54.0, 63.0)
    ax.set_ylim(38, 54)
    ax.tick_params(axis="both", labelsize=14, colors=MUTED, length=0)
    ax.grid(axis="both", color=GRID, linewidth=1, zorder=0)
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(False)
    ax.text(
        0.99,
        0.98,
        "@wontcalltimeout",
        transform=ax.transAxes,
        fontsize=11,
        ha="right",
        va="top",
        color=WATERMARK,
    )

    pyplot.tight_layout(rect=(0, 0, 0.98, 0.835))
    fig.savefig(output_path)
    pyplot.close(fig)


def plot_club_3p_rate_bars(output_path: str) -> None:
    bar_rows = sorted(
        [(lbl, 100 * p3a / fga, is_curry) for lbl, p3a, fga, is_curry in CLUB_SEASONS],
        key=lambda r: r[1],
    )

    seaborn.set_theme(style="white", font="Verdana")
    fig, ax = pyplot.subplots(figsize=(10, 9), facecolor="white")
    ax.set_facecolor("white")

    y_pos = numpy.arange(len(bar_rows))
    for idx, (_, val, is_curry) in enumerate(bar_rows):
        ax.barh(idx, val, height=0.66, color=YELLOW if is_curry else BLUE, zorder=3)
        ax.text(
            val + 0.9,
            idx,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=12.5 if is_curry else 12,
            fontproperties=BOLD_FONT if is_curry else None,
            color=YELLOW_TEXT if is_curry else BLUE,
            zorder=5,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in bar_rows], fontsize=12.5)
    for tick_lbl, (_, _, is_curry) in zip(ax.get_yticklabels(), bar_rows):
        if is_curry:
            tick_lbl.set_color(YELLOW_TEXT)
            tick_lbl.set_fontproperties(BOLD_FONT)
            tick_lbl.set_fontsize(12.5)
        else:
            tick_lbl.set_color("#333333")

    ax.set_xlabel("3P attempt rate", fontsize=18, labelpad=10)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlim(0, 64)
    ax.set_ylim(-0.7, len(bar_rows) - 0.15)
    ax.tick_params(axis="x", labelsize=14, colors=MUTED, length=0)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", color=GRID, linewidth=1, zorder=0)
    ax.grid(axis="y", visible=False)
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(False)

    ax.text(
        0.99,
        0.02,
        "@wontcalltimeout",
        transform=ax.transAxes,
        fontsize=11,
        ha="right",
        va="bottom",
        color=WATERMARK,
    )

    fig.text(
        TITLE_X,
        0.97,
        "No other 50-40-90 shooter comes close\nto Stephen Curry's 3-point rate",
        fontproperties=BOLD_FONT,
        fontsize=26,
        ha="left",
        va="top",
    )
    fig.text(
        TITLE_X,
        0.865,
        "All 14 official NBA 50-40-90 seasons (1986-87 to 2025-26).",
        fontsize=13,
        color=MUTED,
        ha="left",
        va="top",
    )

    pyplot.tight_layout(rect=(0, 0, 0.98, 0.835))
    fig.savefig(output_path)
    pyplot.close(fig)


if __name__ == "__main__":
    plot_curry_fg_vs_3p_rate("data/curry_fg_vs_3p_rate_post2014.png")
    plot_club_3p_rate_bars("data/curry_50_40_90_3p_rate_bars.png")
