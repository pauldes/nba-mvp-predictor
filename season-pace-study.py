import argparse
import datetime

from bs4 import BeautifulSoup
from matplotlib import pyplot
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator, MultipleLocator
import pandas
import seaborn

from nba_mvp_predictor.scrappers import BasketballReferenceScrapper

NUM_CURRENT_LEADERS = 1
NUM_ALL_TIME_LEADERS = 3
SEASON_GAMES = 82
SHOW_FIRST_N_GAMES = 20
CURRENT_SEASON = 2027
DEFAULT_STAT = "fg3a"
BAR_COLOR = "#3478bd"
HIGHLIGHT_COLOR = "#f3bb4a"
MUTED_COLOR = "#999999"
GRID_COLOR = "#ececec"
WATERMARK_COLOR = "#666666"
TITLE_X = 0.02
BOLD_FONT = FontProperties(fname="/System/Library/Fonts/Supplemental/Verdana Bold.ttf")
# Keys are Basketball Reference data-stat names, shared by totals, game logs and leaders pages
STATS = {
    "fg3a": {"abbreviation": "3PA", "title_noun": "3s", "ylabel": "3-point attempts"},
    "fga": {"abbreviation": "FGA", "title_noun": "shots", "ylabel": "Field goal attempts"},
    "pts": {"abbreviation": "PTS", "title_noun": "points", "ylabel": "Points"},
    "trb": {"abbreviation": "TRB", "title_noun": "rebounds", "ylabel": "Rebounds"},
    "ast": {"abbreviation": "AST", "title_noun": "assists", "ylabel": "Assists"},
    "stl": {"abbreviation": "STL", "title_noun": "steals", "ylabel": "Steals"},
    "blk": {"abbreviation": "BLK", "title_noun": "blocks", "ylabel": "Blocks"},
}


def get_player_id(cell) -> str:
    return cell.a["href"].split("/")[-1].removesuffix(".html")


def get_current_leaders(stat: str, top_n: int, current_season: int) -> pandas.DataFrame:
    r = BasketballReferenceScrapper.get_request(f"leagues/NBA_{current_season}_totals.html")
    table = BeautifulSoup(r.content, "html.parser").find("table", id="totals_stats")
    rows = []
    for tr in table.find("tbody").find_all("tr"):
        cells = {cell.get("data-stat"): cell for cell in tr.find_all(["th", "td"])}
        player = cells.get("name_display")
        if player is None or player.a is None:
            continue
        rows.append(
            {
                "Player": player.get_text(),
                "player_id": get_player_id(player),
                "Total": int(cells[stat].get_text() or 0),
            }
        )
    # Traded players have their season total row first, then one row per team
    data = pandas.DataFrame(rows).drop_duplicates(subset="player_id", keep="first")
    data = data.sort_values("Total", ascending=False).head(top_n)
    data["Season"] = current_season
    return data


def get_game_logs(stat: str, player_id: str, season: int) -> pandas.DataFrame:
    r = BasketballReferenceScrapper.get_request(f"players/{player_id[0]}/{player_id}/gamelog/{season}")
    table = BeautifulSoup(r.content, "html.parser").find("table", id="player_game_log_reg")
    rows = []
    for tr in table.find("tbody").find_all("tr"):
        cells = {cell.get("data-stat"): cell.get_text() for cell in tr.find_all(["th", "td"])}
        # Header rows repeat inside the body
        if not cells.get("team_game_num_season", "").isnumeric():
            continue
        # Missed games count as 0 so the x axis follows team games
        rows.append({"Game": int(cells["team_game_num_season"]), "Value": int(cells.get(stat) or 0)})
    return pandas.DataFrame(rows).sort_values("Game")


def get_all_time_leaders(stat: str) -> pandas.DataFrame:
    r = BasketballReferenceScrapper.get_request(f"leaders/{stat}_season.html")
    table = BeautifulSoup(r.content, "html.parser").find("table", id="stats_NBA")
    rows = []
    for tr in table.find("tbody").find_all("tr"):
        cells = tr.find_all(["th", "td"])
        if len(cells) < 4 or cells[1].a is None:
            continue
        rows.append(
            {
                "Player": cells[1].get_text().removesuffix("*"),
                "player_id": get_player_id(cells[1]),
                "Total": int(cells[2].get_text()),
                "Season": int(cells[3].get_text()[:4]) + 1,
            }
        )
    data = pandas.DataFrame(rows).sort_values("Total", ascending=False).reset_index(drop=True)
    data["Rank"] = data.index + 1
    return data


def nudge_labels(values: list, min_gap: float) -> list:
    order = sorted(range(len(values)), key=lambda i: values[i])
    nudged = list(values)
    for previous, current in zip(order, order[1:]):
        nudged[current] = max(nudged[current], nudged[previous] + min_gap)
    return nudged


def format_ordinal(rank: int) -> str:
    if rank % 100 in (11, 12, 13):
        return f"{rank}th"
    return f"{rank}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(rank % 10, 'th') }"


def format_season(season: int) -> str:
    return f"{season - 1}-{str(season)[-2:]}"


def get_title(player: str, stat: str, projected_rank: int) -> str:
    ordinal = "" if projected_rank == 1 else f"{format_ordinal(projected_rank)} "
    return f"{player} is on pace\nfor the {ordinal}most {STATS[stat]['title_noun']} ever"


def plot_results(data: pandas.DataFrame, stat: str, title: str):
    abbreviation = STATS[stat]["abbreviation"]
    seaborn.set_theme(style="white", font="Verdana")
    fig, ax = pyplot.subplots(figsize=(10, 9), facecolor="white")
    ax.set_facecolor("white")
    data = data[data["Game"] <= SHOW_FIRST_N_GAMES]
    labels = []
    for player_season, line in data.groupby("PlayerSeason", sort=False):
        current = line["Current"].iloc[0]
        ax.plot(
            line["Game"],
            line["Cumulative"],
            color=HIGHLIGHT_COLOR if current else BAR_COLOR,
            linewidth=5 if current else 2.5,
            zorder=3 if current else 2,
        )
        last = line.iloc[-1]
        labels.append((player_season, last["Game"], last["Cumulative"], current))
    y_ticks = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(0, data["Cumulative"].max())
    y_max = y_ticks[-1]
    label_ys = nudge_labels([label[2] for label in labels], min_gap=y_max * 0.04)
    for (text, x, _, current), y in zip(labels, label_ys):
        ax.text(
            x + 0.3,
            y,
            text,
            fontproperties=BOLD_FONT if current else None,
            fontsize=16 if current else 13,
            color=HIGHLIGHT_COLOR if current else BAR_COLOR,
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
            zorder=4,
        )
    fig.text(TITLE_X, 0.97, title, fontproperties=BOLD_FONT, fontsize=26, ha="left", va="top")
    fig.text(
        TITLE_X,
        0.865,
        f"Total {abbreviation} by team game. All-time leaders at season pace (total / {SEASON_GAMES}). "
        f"As of {datetime.date.today():%b %-d, %Y}.",
        fontsize=13,
        color=MUTED_COLOR,
        ha="left",
        va="top",
    )
    ax.set_xlabel("Team games", fontsize=18, labelpad=10)
    ax.set_ylabel(STATS[stat]["ylabel"], fontsize=18, labelpad=10)
    ax.tick_params(axis="both", labelsize=14, colors=MUTED_COLOR, length=0)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.set_yticks(y_ticks)
    ax.set_xlim(0, SHOW_FIRST_N_GAMES + 9)
    ax.set_ylim(0, y_max)
    ax.set_xticks(range(0, SHOW_FIRST_N_GAMES + 1, 5))
    ax.grid(axis="both", color=GRID_COLOR, linewidth=1, zorder=0)
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(False)
    # Lines rise to the top right, so the watermark goes to the empty bottom right
    ax.text(
        0.99,
        0.02,
        "@wontcalltimeout",
        transform=ax.transAxes,
        fontsize=11,
        rotation=90,
        ha="right",
        va="bottom",
        color=WATERMARK_COLOR,
    )
    pyplot.tight_layout(rect=(0, 0, 0.98, 0.835))
    fig.savefig(f"data/season_pace_{stat}.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stat", nargs="?", default=DEFAULT_STAT, choices=STATS.keys())
    stat = parser.parse_args().stat
    data = []
    current_leaders = get_current_leaders(stat, top_n=NUM_CURRENT_LEADERS, current_season=CURRENT_SEASON)
    for leader in current_leaders.to_dict(orient="records"):
        game_log = get_game_logs(stat, leader["player_id"], leader["Season"])
        game_log = pandas.concat([pandas.DataFrame({"Game": [0], "Value": [0]}), game_log])
        game_log["Cumulative"] = game_log["Value"].cumsum()
        game_log["PlayerSeason"] = f"{leader['Player'].split(' ')[-1]} {format_season(leader['Season'])}"
        game_log["Current"] = True
        data.append(game_log)
    all_time = get_all_time_leaders(stat)
    for leader in all_time.head(NUM_ALL_TIME_LEADERS).to_dict(orient="records"):
        # Straight pace line from 0 to the season total at game 82
        game_log = pandas.DataFrame({"Game": range(SEASON_GAMES + 1)})
        game_log["Cumulative"] = game_log["Game"] * leader["Total"] / SEASON_GAMES
        game_log["PlayerSeason"] = (
            f"{leader['Player'].split(' ')[-1]} {format_season(leader['Season'])} "
            f"(#{leader['Rank']}, {leader['Total']:,} {STATS[stat]['abbreviation']})"
        )
        game_log["Current"] = False
        data.append(game_log)
    data = pandas.concat(data)
    current = data[data["Current"]].iloc[-1]
    projected_total = current["Cumulative"] / current["Game"] * SEASON_GAMES
    projected_rank = int((all_time["Total"] > projected_total).sum()) + 1
    if projected_rank > len(all_time):
        raise ValueError(f"Projected total {projected_total:.0f} is below the all-time leaders list")
    print(f"{stat}: projected {projected_total:.0f}, rank {projected_rank}")
    plot_results(data, stat, get_title(current_leaders["Player"].iloc[0], stat, projected_rank))


if __name__ == "__main__":
    main()
