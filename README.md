# SFO Security Lane Scheduling
Jason Adix

# Introduction

I fly a fair amount, and quite literally the only thing I care about when I'm deciding when to leave my house, is the security line. I'm from Milwaukee & Madison, where you you essentially just walk straight through. I thought this was the norm everywhere until I made the grave mistake of flying out of Death's door; O'Hare International Airport. Unfortunately, O'Hare's data was not publicly available, so with the data from San Francisco, I wanted to look into how we could improve this system. 

In short, I wanted to know how many lanes SFO needs open and when.

Skipping to the end, Scheduling lanes in 8 hour shifts covers a
busy day at SFO with 848 lane hours, which is 27% less than keeping
every terminal at its peak all day. The least it could possibly be is
667. The International Terminal is the highest priority, since it has the least prevalence
of TSA Pre-Check for obvious reasons, and thus the lowest security ratings from
passenger surveys.

# The Problem

One standard lane can screen about 150 people an hour. That number comes
from the TSA Administrator, who told Congress in 2016 that at peak, with
an efficient team, a standard lane moves about 150 people an hour and a
PreCheck lane about 250
([testimony](https://archive.org/details/CSPAN3_20160607_140000_TSA_Administrator_Peter_Neffenger_Testifies_on_Airport_Security_Wait_Times/start/5760/end/5820)).
I use 150 for every lane, since the TSA data doesn’t split out PreCheck (and under 2026 rules there probably isn't that much of a difference).

So 600 people in an hour need 4 lanes. The problem is a checkpoint is
open about 20 hours a day and people don’t show up evenly. Here is one
real day to show what I mean. It’s Terminal 3 on Friday, November 20,
2026, from the TSA data I get to later. I divided each hour by
150 to get lanes.

``` python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pulp

sns.set_theme()

day = pd.read_csv("data/clean/tsa_sfo_hourly.csv", parse_dates=["datetime"])
day = day[day["checkpoint"] == "Security Checkpoint F-1"]
day = day[day["datetime"].dt.strftime("%Y-%m-%d") == "2026-11-20"].copy()
day["hour"] = day["datetime"].dt.hour
day["lanes"] = np.ceil(day["pax"] / 150).astype(int)

peak = day["lanes"].max()
average = int(np.ceil(day["lanes"].mean()))

print("most people in one hour:", day["pax"].max())
print("lane hours needed:", day["lanes"].sum())
print("lane hours with the peak open all day:", peak * len(day))
```

    most people in one hour: 2226
    lane hours needed: 140
    lane hours with the peak open all day: 330

``` python
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

# left side, the peak number of lanes open all day
axes[0].bar(day["hour"], peak, color="lightgray", label="Open with nobody to screen")
axes[0].bar(day["hour"], day["lanes"], color="lightblue", label="Lanes needed")
axes[0].set_title(f"Staff for the peak ({peak} lanes all day)")

# right side, the average number of lanes open all day
axes[1].bar(day["hour"], day["lanes"], color="tab:red", label="Lanes short")
axes[1].bar(day["hour"], day["lanes"].clip(upper=average), color="lightblue", label="Lanes covered")
axes[1].set_title(f"Staff for the average ({average} lanes all day)")

for ax in axes:
    ax.set_xlabel("Hour of day")
    ax.legend(loc="upper right")
axes[0].set_ylabel("Lanes")
axes[0].set_ylim(0, peak + 4)
axes[0].set_yticks(range(0, 20, 5))
fig.suptitle("Two Easy Ways to Staff Terminal 3 on November 20, 2026", fontsize=14)
plt.tight_layout()
plt.show()
```

![](README_files/figure-commonmark/cell-4-output-1.png)

At 7 am that day 2,226 people went through, which is 15 lanes.

The lazy fix is on the left, open 15 lanes all day since that covers the
worst hour. That is 330 lane hours when the day only needed 140, so more
than half of it is lanes open with nobody to screen. Lanes are run by
officers and officers work shifts, so that is a lot of people standing
around.

The other easy answer is on the right, staff for the average, which is 7
lanes. Now 7 am is 8 lanes short. Both options here are poor.

So the real question isn’t how many lanes each hour needs. It’s what is
the smallest set of **shifts** that covers every hour of the day. That's
the conclusion we get to in the end. 

# Lane Scheduling at SFO

## Do people care about the Line?

For this I used the SFO Customer Survey. SFO asks about 3,000 passengers
a year to rate basically everything, from the restrooms to security, and
puts the raw answers on
[DataSF](https://data.sf.gov/browse?q=SFO+customer+survey). I’m using
2014 to 2018, which are the newest years they have published. That is
older than I’d like, and I come back to that later.

Every year the file is a little bit different, so the first thing I
needed to do was make them not different.

``` python
def read_survey(year):
    df = pd.read_csv(f"data/raw/sfo_survey/sfo_survey_{year}.csv", low_memory=False)
    # 2016 has "*RESPNUM" as the first column for some reason
    df.columns = df.columns.str.lower().str.strip().str.replace("*", "")
    # the boarding area column is called "area" in 2014 and "barea" after that
    df = df.rename(columns={"area": "barea"})
    df["year"] = year
    # "would you recommend SFO" was only asked in 2017 and 2018
    if "netpro" not in df.columns:
        df["netpro"] = None
    return df
```

``` python
keep = ["year", "respnum", "barea", "q14passthru", "netpro"]

survey = pd.concat([read_survey(y)[keep] for y in [2014, 2015, 2016, 2017, 2018]],
                   ignore_index=True)
survey
```

<div>

|       | year | respnum | barea | q14passthru | netpro |
|-------|------|---------|-------|-------------|--------|
| 0     | 2014 | 1       | D     | 5           | None   |
| 1     | 2014 | 2       | D     | 4           | None   |
| 2     | 2014 | 3       | D     | 5           | None   |
| 3     | 2014 | 4       | D     | 5           | None   |
| 4     | 2014 | 5       | D     | 5           | None   |
| ...   | ...  | ...     | ...   | ...         | ...    |
| 14498 | 2018 | 9001    | F     | 4           | 7      |
| 14499 | 2018 | 2971    | F     | 5           | 9      |
| 14500 | 2018 | 9002    | F     | 4           | 9      |
| 14501 | 2018 | 9004    | G     | 5           | 10     |
| 14502 | 2018 | 9003    | D     | 0           | 11     |

<p>14503 rows × 5 columns</p>
</div>

Every row is one passenger, and the answers are codes. I only need two
of the questions. `q14passthru` is how easy it was to pass through
security (1 is difficult, 5 is easy) and `netpro` is how likely they are
to recommend SFO from 0 to 10. The data dictionary says ratings go from
1 to 5, but **6 means “not applicable” and 0 means blank**. I almost
missed this. If you just take the average, the 6s make everything look
better than it is, and we don't want to give TSA any free passes.

``` python
survey["q14passthru"] = pd.to_numeric(survey["q14passthru"], errors="coerce")
survey.loc[~survey["q14passthru"].between(1, 5), "q14passthru"] = None

# recommend score is 0 to 10, and 11 means blank
survey["netpro"] = pd.to_numeric(survey["netpro"], errors="coerce")
survey.loc[survey["netpro"] > 10, "netpro"] = None

survey.groupby("year")[["q14passthru", "netpro"]].mean().round(2)
```

<div>

|      | q14passthru | netpro |
|------|-------------|--------|
| year |             |        |
| 2014 | 4.34        | NaN    |
| 2015 | 4.32        | NaN    |
| 2016 | 4.18        | NaN    |
| 2017 | 4.31        | 8.34   |
| 2018 | 4.09        | 8.07   |

</div>

They only asked the recommend question in 2017 and 2018.

So does the security rating move with the recommend score? A 9 or 10 is
a promoter, 0 to 6 is a detractor.

``` python
nps = survey.dropna(subset=["netpro", "q14passthru"]).copy()
nps["group"] = pd.cut(nps["netpro"], bins=[-1, 6, 8, 10],
                      labels=["detractor", "passive", "promoter"])

groups = pd.crosstab(nps["q14passthru"], nps["group"], normalize="index")
groups.plot(kind="bar", stacked=True, figsize=(8, 5),
            color=["tab:red", "lightgray", "tab:green"])
plt.title("Would You Recommend SFO? By How Security Went")
plt.xlabel("How easy was security (1 = difficult, 5 = easy)")
plt.ylabel("Share of passengers")
plt.xticks(rotation=0)
plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
plt.show()
```

![](README_files/figure-commonmark/cell-8-output-1.png)

Of the people who said security was difficult, more than half are
detractors. Of the people who said it was easy, almost 70% are
promoters. That is a fairly big swing for something that takes maybe 15
minutes of a trip.

I get that this is a correlation, and somebody who is annoyed at the
airport in general is probably going to rate everything lower. But it’s
a sizable enough gap that it's worth mentioning, and you can make your own interpretations.

The next thing I wondered is if it’s the same everywhere in the airport.
The survey has the boarding area (A through G) for each passenger, and
each boarding area belongs to a terminal.

``` python
area_to_terminal = {"A": "International", "G": "International",
                    "B": "Terminal 1", "C": "Terminal 1",
                    "D": "Terminal 2",
                    "E": "Terminal 3", "F": "Terminal 3"}
survey["terminal"] = survey["barea"].map(area_to_terminal)

survey_terminal = (
    survey
    .groupby("terminal")
    .agg(security_rating=("q14passthru", "mean"),
         recommend_score=("netpro", "mean"))
    .round(2)
)
survey_terminal
```

<div>

|               | security_rating | recommend_score |
|---------------|-----------------|-----------------|
| terminal      |                 |                 |
| International | 4.15            | 8.07            |
| Terminal 1    | 4.41            | 8.30            |
| Terminal 2    | 4.27            | 8.36            |
| Terminal 3    | 4.26            | 8.33            |

</div>

International had the lowest average security rating and recommendation
score. 

## The TSA Data

Now I needed to know how many people actually go through each
checkpoint. The TSA posts this every week in their [FOIA reading
room](https://www.tsa.gov/foia/readingroom), for every checkpoint in the
country, by hour, which is honestly great. The problem is that it’s a
PDF of about 1,400 pages a week, and it looks like this:

                  Hour                                                          Total Pax
     Date         of      Airport                          City        State   Checkpoint      + Crew
                  Day                                                                            PAX
                                                                               Security Checkpoint A    11
                                                                               Security Checkpoint B    21
                         SFO   San Francisco International  San Francisco  CA  Security Checkpoint D     9
                                                                               Security Checkpoint F-1  34
                                                                               Security Checkpoint G    12

The airport only shows up once, in the middle of its checkpoints, and
the date and hour only show up once for a block that can run 10 pages.
Reading it line by line does not work. I tried.

What ended up working is that every cell in the PDF is drawn as a box.
So with `pdfplumber` I can get the boxes, put every word in the box it
sits inside, and then for each passenger count look up which date, hour,
airport and checkpoint box is at the same height on the page.

``` python
import pdfplumber

def read_page(page):
    words = page.extract_words()
    header, header_bottom = find_header(page, words)

    # get the cell boxes for each column (skip the header row)
    boxes = []
    for r in page.rects:
        if r["top"] < header_bottom or r["bottom"] - r["top"] < 5:
            continue
        col = which_col(r, header)
        if col is not None:
            boxes.append({"col": col, "top": r["top"], "bottom": r["bottom"],
                          "x0": r["x0"], "x1": r["x1"], "words": []})

    # put each word in the box it is inside
    for w in words:
        mid_y = (w["top"] + w["bottom"]) / 2
        mid_x = (w["x0"] + w["x1"]) / 2
        for b in boxes:
            if b["x0"] <= mid_x <= b["x1"] and b["top"] <= mid_y <= b["bottom"]:
                b["words"].append((w["top"], w["x0"], w["text"]))
                break

    for b in boxes:
        b["text"] = " ".join(t for _, _, t in sorted(b["words"]))

    def box_at(col, y):
        for b in boxes:
            if b["col"] == col and b["top"] <= y <= b["bottom"]:
                return b["text"]

    # one row for every passenger count
    rows = []
    for b in boxes:
        if b["col"] == "pax" and b["text"] != "":
            y = (b["top"] + b["bottom"]) / 2
            rows.append({"date": box_at("date", y), "hour": box_at("hour", y),
                         "airport": box_at("code", y),
                         "checkpoint": box_at("checkpoint", y), "pax": b["text"]})
    return rows
```

`pdfplumber` is slow, so the script first uses `pdftotext` to find the
pages that mention SFO and only reads those. It also has to find the
columns from the header on every page, because the 2025 PDFs put them in
different places than the 2026 ones. So that’s fun.

I ran it on 8 weeks from fall 2026 plus the two weeks around
Thanksgiving 2025.

``` python
tsa = pd.read_csv("data/clean/tsa_sfo_hourly.csv", parse_dates=["datetime"])
tsa = tsa.drop(columns="file")
tsa
```

<div>

|       | datetime            | airport | checkpoint              | pax |
|-------|---------------------|---------|-------------------------|-----|
| 0     | 2025-11-16 00:00:00 | SFO     | Security Checkpoint A   | 7   |
| 1     | 2025-11-16 00:00:00 | SFO     | Security Checkpoint B   | 2   |
| 2     | 2025-11-16 00:00:00 | SFO     | Security Checkpoint D   | 2   |
| 3     | 2025-11-16 00:00:00 | SFO     | Security Checkpoint F-1 | 3   |
| 4     | 2025-11-16 00:00:00 | SFO     | Security Checkpoint G   | 9   |
| ...   | ...                 | ...     | ...                     | ... |
| 11690 | 2026-11-21 23:00:00 | SFO     | Security Checkpoint A   | 27  |
| 11691 | 2026-11-21 23:00:00 | SFO     | Security Checkpoint B   | 114 |
| 11692 | 2026-11-21 23:00:00 | SFO     | Security Checkpoint D   | 146 |
| 11693 | 2026-11-21 23:00:00 | SFO     | Security Checkpoint F-1 | 97  |
| 11694 | 2026-11-21 23:00:00 | SFO     | Security Checkpoint G   | 39  |

<p>11695 rows × 4 columns</p>
</div>

I didn’t fully trust the parser, so I checked a few hours against the
PDF by hand. The page above is midnight on November 15:

``` python
tsa[tsa["datetime"] == "2026-11-15 00:00"]
```

<div>

|       | datetime   | airport | checkpoint              | pax |
|-------|------------|---------|-------------------------|-----|
| 10517 | 2026-11-15 | SFO     | Security Checkpoint A   | 11  |
| 10518 | 2026-11-15 | SFO     | Security Checkpoint B   | 21  |
| 10519 | 2026-11-15 | SFO     | Security Checkpoint D   | 9   |
| 10520 | 2026-11-15 | SFO     | Security Checkpoint F-1 | 34  |
| 10521 | 2026-11-15 | SFO     | Security Checkpoint G   | 12  |

</div>

Same numbers. There are two employee checkpoints in there that are only
for workers and crew, so I dropped those, and then added the terminal
the same way I did for the survey.

``` python
tsa = tsa[~tsa["checkpoint"].str.startswith("Employee")].copy()

checkpoint_to_terminal = {"Security Checkpoint A": "International",
                          "Security Checkpoint G": "International",
                          "Security Checkpoint B": "Terminal 1",
                          "Security Checkpoint T1 B Mezzanine": "Terminal 1",
                          "Security Checkpoint D": "Terminal 2",
                          "Security Checkpoint F-1": "Terminal 3"}
tsa["terminal"] = tsa["checkpoint"].map(checkpoint_to_terminal)
tsa["date"] = tsa["datetime"].dt.date
tsa["hour"] = tsa["datetime"].dt.hour
```

One thing I’m not sure about here. The TSA data has no separate
checkpoint for boarding areas C or E, so I’m counting B as Terminal 1 (B
and C) and F-1 as Terminal 3 (E and F). 

## What the Hours Look Like

I put each hour in its own column and treated unreported hours as zero.

``` python
by_hour = tsa.pivot_table(index=["checkpoint", "date"], columns="hour",
                          values="pax", aggfunc="sum", fill_value=0)

# 24 columns is too wide to read, so just a few of the hours
by_hour[[4, 6, 8, 12, 16, 20, 21]].head()
```

<div>

<table class="dataframe" data-quarto-postprocess="true" data-border="1">
<thead>
<tr style="text-align: right;">
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th">hour</th>
<th data-quarto-table-cell-role="th">4</th>
<th data-quarto-table-cell-role="th">6</th>
<th data-quarto-table-cell-role="th">8</th>
<th data-quarto-table-cell-role="th">12</th>
<th data-quarto-table-cell-role="th">16</th>
<th data-quarto-table-cell-role="th">20</th>
<th data-quarto-table-cell-role="th">21</th>
</tr>
<tr>
<th data-quarto-table-cell-role="th">checkpoint</th>
<th data-quarto-table-cell-role="th">date</th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="5" data-quarto-table-cell-role="th"
data-valign="top">Security Checkpoint A</td>
<td data-quarto-table-cell-role="th">2025-11-16</td>
<td>207</td>
<td>76</td>
<td>256</td>
<td>961</td>
<td>551</td>
<td>1080</td>
<td>1391</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2025-11-17</td>
<td>177</td>
<td>116</td>
<td>234</td>
<td>1125</td>
<td>353</td>
<td>1160</td>
<td>1318</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2025-11-18</td>
<td>23</td>
<td>326</td>
<td>194</td>
<td>598</td>
<td>392</td>
<td>1064</td>
<td>1646</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2025-11-19</td>
<td>20</td>
<td>260</td>
<td>211</td>
<td>907</td>
<td>357</td>
<td>973</td>
<td>1563</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2025-11-20</td>
<td>171</td>
<td>72</td>
<td>319</td>
<td>1260</td>
<td>362</td>
<td>1269</td>
<td>1691</td>
</tr>
</tbody>
</table>

</div>

Each row is one checkpoint on one day. A heatmap of the average day is
easier to read than the table.

``` python
plt.figure(figsize=(12, 4))
sns.heatmap(by_hour.groupby("checkpoint").mean(), cmap="Reds",
            cbar_kws={"label": "avg people per hour"})
plt.title("Average People Screened per Hour by Checkpoint")
plt.xlabel("Hour of day")
plt.ylabel("")
plt.show()
```

![](README_files/figure-commonmark/cell-15-output-1.png)

It’s basically two different airports. The domestic checkpoints (B, D,
F-1) get hit first thing in the morning. The international checkpoints
(A and G) are quiet in the morning and get slammed at night, when the
long flights to Asia and Europe leave.

Next I added the checkpoints together by terminal, to see if the shape
changes with the day of the week.

``` python
# add up the checkpoints in each terminal
terminal_total = tsa.groupby(["terminal", "date", "hour"], as_index=False)["pax"].sum()

# if a terminal had nobody in an hour there is no row for it at all.
# going wide fills those in with a 0, and melt puts it back to long
terminal_wide = terminal_total.pivot_table(index=["terminal", "date"], columns="hour",
                                           values="pax", fill_value=0).reset_index()
terminal_hour = terminal_wide.melt(id_vars=["terminal", "date"], var_name="hour", value_name="pax")
terminal_hour["hour"] = terminal_hour["hour"].astype(int)
terminal_hour["weekday"] = pd.to_datetime(terminal_hour["date"]).dt.day_name()
```

``` python
weekday_curves = terminal_hour.groupby(["terminal", "weekday", "hour"], as_index=False)["pax"].mean()
order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

g = sns.relplot(data=weekday_curves, x="hour", y="pax", hue="terminal", kind="line",
                col="weekday", col_order=order, col_wrap=4, height=3, aspect=1.2)
g.fig.suptitle("People Screened per Hour by Terminal and Day of the Week", y=1.05)
g.set_titles(col_template="{col_name}")
g.set_axis_labels("Hour of day", "People")
plt.show()
```

![](README_files/figure-commonmark/cell-17-output-1.png)

The size changes with the day but the shape doesn’t. Every day of
the week, the domestic terminals peak in the morning and International
has its spike at night.

``` python
avg_hour = terminal_hour.groupby(["terminal", "hour"], as_index=False)["pax"].mean()

# the row with the most people for each terminal
busiest = avg_hour.loc[avg_hour.groupby("terminal")["pax"].idxmax()]

tsa_terminal = busiest.set_index("terminal")
tsa_terminal = tsa_terminal.rename(columns={"hour": "busiest_hour", "pax": "people_in_busiest_hour"})
tsa_terminal["people_in_busiest_hour"] = tsa_terminal["people_in_busiest_hour"].round().astype(int)
# show the hour as 9 pm instead of 21
tsa_terminal["busiest_hour"] = pd.to_datetime(tsa_terminal["busiest_hour"], format="%H").dt.strftime("%-I %p").str.lower()
tsa_terminal.join(survey_terminal)
```

<div>

|  | busiest_hour | people_in_busiest_hour | security_rating | recommend_score |
|----|----|----|----|----|
| terminal |  |  |  |  |
| International | 9 pm | 1863 | 4.15 | 8.07 |
| Terminal 1 | 6 am | 1724 | 4.41 | 8.30 |
| Terminal 2 | 7 am | 1290 | 4.27 | 8.36 |
| Terminal 3 | 7 am | 1448 | 4.26 | 8.33 |

</div>

Now the two datasets are side by side. The International Terminal has
the biggest single rush of the whole airport, almost 1,900 people an
hour at 9 pm, and it’s also the terminal where passengers rated security
the worst.

I get that this isn’t a clean comparison. The survey is from 2014 to
2018 and the TSA counts are from 2025 and 2026, so these are not the
same passengers, and SFO has changed since then (Terminal 1 was
completely rebuilt). I can compare terminal to terminal, but at the end of the day it's the same
bones; international flights leave later and these passengers are dealing with tired,
overworked & understaffed TSA agents that likely result in lower ratings.

## Building the Schedule

I wanted the schedule to cover a busy day. For each terminal and hour, I
took the 90th percentile of screenings, divided by 150 and rounded up to
the next whole lane.

``` python
CAPACITY = 150

busy_day = terminal_hour.groupby(["terminal", "hour"])["pax"].quantile(0.9).unstack("terminal")
lanes_needed = np.ceil(busy_day / CAPACITY).astype(int)
lanes_needed.T
```

<div>

| hour | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | ... | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| terminal |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| International | 1 | 1 | 0 | 0 | 2 | 2 | 4 | 7 | 10 | 12 | ... | 11 | 10 | 7 | 9 | 7 | 9 | 13 | 16 | 12 | 4 |
| Terminal 1 | 1 | 0 | 0 | 2 | 10 | 14 | 14 | 12 | 12 | 12 | ... | 10 | 9 | 9 | 8 | 8 | 8 | 9 | 8 | 6 | 2 |
| Terminal 2 | 1 | 0 | 0 | 3 | 5 | 7 | 9 | 11 | 8 | 11 | ... | 7 | 7 | 6 | 6 | 5 | 6 | 6 | 5 | 3 | 1 |
| Terminal 3 | 1 | 0 | 0 | 3 | 4 | 7 | 9 | 12 | 8 | 9 | ... | 6 | 7 | 5 | 6 | 4 | 6 | 6 | 5 | 5 | 2 |

<p>4 rows × 24 columns</p>
</div>

I set up the shift model with three choices in mind.

- the decision, how many lanes start an 8 hour shift at each hour
- the goal, use as few shifts as possible
- the constraints, every hour has at least the lanes it needs, and never
  more than the terminal’s peak (it only has so many lanes)

That’s an integer program, so I used `pulp`.

``` python
SHIFT = 8
START_HOURS = range(3, 21)

def is_working(start, hour):
    end = start + SHIFT
    if end <= 24:
        return start <= hour < end
    # the shift runs past midnight, so it also covers the first hours of the next day
    return hour >= start or hour < end - 24

def schedule_lanes(need):
    model = pulp.LpProblem("Lane_Schedule", pulp.LpMinimize)
    starts = {s: pulp.LpVariable(f"start_{s}", lowBound=0, cat="Integer") for s in START_HOURS}

    model += pulp.lpSum(starts.values()), "Total_Shifts"

    for hour in range(24):
        if need[hour] > 0:
            working = pulp.lpSum(starts[s] for s in START_HOURS if is_working(s, hour))
            model += working >= need[hour], f"Need_{hour}"
            # a terminal only has so many lanes, so never schedule more than the peak
            model += working <= need.max(), f"Max_{hour}"

    model.solve(pulp.PULP_CBC_CMD(msg=False))
    # stop if the solver didn't actually find an answer
    assert pulp.LpStatus[model.status] == "Optimal"
    return {s: round(v.value()) for s, v in starts.items()}
```

``` python
results = []
on_shift = {}
for terminal in lanes_needed.columns:
    need = lanes_needed[terminal]
    starts = schedule_lanes(need)

    # count the lanes that are on shift in each hour
    lanes_on = []
    for hour in range(24):
        count = 0
        for s in START_HOURS:
            if is_working(s, hour):
                count = count + starts[s]
        lanes_on.append(count)
    on_shift[terminal] = lanes_on

    results.append({
        "terminal": terminal,
        "peak_lanes": need.max(),
        "lane_hours_peak_all_day": need.max() * (need > 0).sum(),
        "lane_hours_scheduled": sum(starts.values()) * SHIFT,
        "lane_hours_needed": need.sum(),
    })
results = pd.DataFrame(results)
results["pct_saved"] = (1 - results["lane_hours_scheduled"] / results["lane_hours_peak_all_day"]) * 100
results["pct_saved"] = results["pct_saved"].round().astype(int)
results
```

<div>

|  | terminal | peak_lanes | lane_hours_peak_all_day | lane_hours_scheduled | lane_hours_needed | pct_saved |
|----|----|----|----|----|----|----|
| 0 | International | 16 | 352 | 248 | 185 | 30 |
| 1 | Terminal 1 | 14 | 308 | 272 | 204 | 12 |
| 2 | Terminal 2 | 11 | 242 | 160 | 143 | 34 |
| 3 | Terminal 3 | 12 | 264 | 168 | 135 | 36 |

</div>

`lane_hours_peak_all_day` is the lazy plan from the start, just keep the
peak number of lanes open the whole time. The schedule beats it at every
terminal, by 12% at Terminal 1 and by 30% or more at the other three.

`lane_hours_needed` is the other end, the lanes each hour needs added
up. No schedule made of shifts can go below it.

``` python
total_peak = results["lane_hours_peak_all_day"].sum()
total_scheduled = results["lane_hours_scheduled"].sum()
total_needed = results["lane_hours_needed"].sum()
print("peak all day:", total_peak)
print("scheduled:", total_scheduled)
print("saved:", total_peak - total_scheduled)
print("needed:", total_needed)
```

    peak all day: 1166
    scheduled: 848
    saved: 318
    needed: 667

Added up, the whole airport goes from 1,166 lane hours a day to 848.
That is 318 fewer, or about 27%. It is still 181 more than the 667 the
hours actually need, but it beats the alternative of max-staffing or mean-staffing.

``` python
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)

for ax, terminal in zip(axes.flat, lanes_needed.columns):
    ax.bar(range(24), lanes_needed[terminal], color="lightblue", label="Lanes needed (busy day)")
    ax.step(range(24), on_shift[terminal], where="mid", color="red", linewidth=2, label="Lanes scheduled")
    ax.axhline(y=lanes_needed[terminal].max(), color="gray", linestyle="--", label="Peak all day")
    ax.set_title(terminal)
    ax.set_xticks(range(0, 24, 4))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Lanes")

axes[0, 0].legend(loc="upper left", frameon=True, fontsize=8)
fig.suptitle("Lanes Needed and Lanes Scheduled by Terminal", fontsize=14)
plt.tight_layout()
plt.show()
```

![](README_files/figure-commonmark/cell-23-output-1.png)

At International, the schedule calls for 16 lanes at 9 pm. Several of
the shifts covering that rush are still on the clock at 1 am, when
screenings have dropped off.

The 150 people per lane is a peak number for a good team, and it’s from
2016, so real lanes are probably a little slower and PreCheck lanes are
faster. The exact lane counts would move with a different number. I
don’t think the shape of the day would.

## Checking It Against Real Days

The schedule is built from the 90th percentile, so I wanted to see what
it does on the 70 days I have. For every terminal and hour I
compared the people who really came through to what the scheduled lanes
could screen.

``` python
def pct_hours_short(lanes_on):
    check = terminal_hour.copy()
    check["lanes_on"] = [lanes_on[t][h] for t, h in zip(check["terminal"], check["hour"])]
    check["short"] = check["pax"] > check["lanes_on"] * CAPACITY
    return (check.groupby("terminal")["short"].mean() * 100).round(1)

pct_hours_short(on_shift).to_frame("pct_of_hours_short")
```

<div>

|               | pct_of_hours_short |
|---------------|--------------------|
| terminal      |                    |
| International | 2.6                |
| Terminal 1    | 2.0                |
| Terminal 2    | 3.1                |
| Terminal 3    | 1.8                |

</div>

The schedule comes up short in 2 to 3% of the hours. That is better than
I expected from a 90th percentile, and the reason is the extra lanes
that 8 hour shifts leave on the clock.

## What I’d Do With This

I’d start with the evening shifts at International. It has the biggest
rush in the airport, and much of the extra coverage falls after
midnight. I’d try shorter evening shifts there and compare the lane
hours. I didn’t model that change, so I can’t say how much it would
save.

## AI Use Declared

AI assistance was used for the following.

- Organizing the GitHub repository, writing the requirements file and
  getting the Quarto file to render.
- Writing the script that turns the TSA’s weekly PDFs into a CSV. I
  spot-checked the CSV against the PDFs.
- Setting up the lane scheduling model in PuLP, which I hadn’t used
  before.
- Reviewing the finished project. Checking for typos/logical inconsistencies. 
