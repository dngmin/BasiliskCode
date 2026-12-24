import pandas as pd
import datetime


def read_raw_data(path):
    df = pd.read_csv(path)

    df["DATE"] = pd.to_datetime(
        df["DATE"],
        format="%Y-%m-%d"
    )

    return df


def get_msis_index(epoch, df):
    parts = epoch.split()

    date = datetime.datetime.strptime(
        f"{parts[0]} {parts[1]} {parts[2]}",
        "%Y %B %d"
    )

    if date.date() >= datetime.date(2025, 5, 5):
        date = date.replace(day=1)

    target = df[df["DATE"] == date]

    if target.empty:
        raise ValueError(f"Date not found: {date.strftime('%Y/%m/%d')}")

    return target.index[0]


def get_data(df, idx):
    target = df.iloc[idx]

    target_date = target["DATE"].date()

    if target_date >= datetime.date(2027, 1, 31):
        target_m1 = target
        target_m2 = target
        target_m3 = target
    else:
        target_m1 = df.iloc[idx - 1]
        target_m2 = df.iloc[idx - 2]
        target_m3 = df.iloc[idx - 3]

    print(target_date)

    data = {
        "ap_24_0": target_m1["AP_AVG"],

        "ap_3_0": target_m1["AP8"],
        "ap_3_-3": target_m1["AP7"],
        "ap_3_-6": target_m1["AP6"],
        "ap_3_-9": target_m1["AP5"],
        "ap_3_-12": target_m1["AP4"],
        "ap_3_-15": target_m1["AP3"],
        "ap_3_-18": target_m1["AP2"],
        "ap_3_-21": target_m1["AP1"],

        "ap_3_-24": target_m2["AP8"],
        "ap_3_-27": target_m2["AP7"],
        "ap_3_-30": target_m2["AP6"],
        "ap_3_-33": target_m2["AP5"],
        "ap_3_-36": target_m2["AP4"],
        "ap_3_-39": target_m2["AP3"],
        "ap_3_-42": target_m2["AP2"],
        "ap_3_-45": target_m2["AP1"],

        "ap_3_-48": target_m3["AP8"],
        "ap_3_-51": target_m3["AP7"],
        "ap_3_-54": target_m3["AP6"],
        "ap_3_-57": target_m3["AP5"],

        "f107_1944_0": target["F10.7_OBS_LAST81"],
        "f107_24_-24": target_m2["F10.7_OBS"]
    }

    return data


if __name__ == "__main__":

    epoch_str = "2022 JANUARY 01 00:00:00 (UTC)"

    df = read_raw_data(
        "workspace/data/raw/atmosphere/SW-Last5Years.csv"
    )

    msis_idx = get_msis_index(epoch_str, df)

    data = get_data(df, msis_idx)

    print(data)
