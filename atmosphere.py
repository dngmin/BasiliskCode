import pandas as pd
import datetime

def read_raw_data(path):
    cols = [
        'yy', 'mm', 'dd', 'BSRN', 'ND', 
        'Kp1', 'Kp2', 'Kp3', 'Kp4', 'Kp5', 'Kp6', 'Kp7', 'Kp8', 
        'Sum', 'Ap0', 'Ap3', 'Ap6', 'Ap9', 'Ap12', 'Ap15', 'Ap18', 'Ap21', 
        'Avg', 'Cp', 'C9', 'ISN', 
        'F10.7_Adj', "Q", 'Ctr81_Adj', 'Lst81_Adj', 
        'F10.7_Obs', 'Ctr81_Obs', 'Lst81_Obs'
    ]
    df = pd.read_csv(
        path, 
        sep=r'\s+', 
        names=cols, 
        comment='#', 
        skiprows=24,      # ここでスキップする行数を指定
        engine='python',
        index_col = False
    )
    return df

def get_msis_index(epoch, df):
    parts = epoch.split()
    yy = parts[0]
    mm = ("0" + str(datetime.datetime.strptime(parts[1], "%B").month))[-2:]
    dd = parts[2]

    df = df.copy()
    target = df[(df["yy"] == yy) & (df["mm"] == mm) & (df["dd"] == dd)]
    return target.index[0]

def get_data(df, idx):
    target = df.iloc[idx]
    target_m1 = df.iloc[idx - 1]
    target_m2 = df.iloc[idx - 2]
    target_m3 = df.iloc[idx - 3]

    data = {
        "ap_24_0": target_m1["Avg"],
        "ap_3_0": target_m1["Ap21"], "ap_3_-3": target_m1["Ap18"], "ap_3_-6": target_m1["Ap15"], "ap_3_-9": target_m1["Ap12"],
        "ap_3_-12": target_m1["Ap9"], "ap_3_-15": target_m1["Ap6"], "ap_3_-18": target_m1["Ap3"], "ap_3_-21": target_m1["Ap0"],
        "ap_3_-24": target_m2["Ap21"], "ap_3_-27": target_m2["Ap18"], "ap_3_-30": target_m2["Ap15"], "ap_3_-33": target_m2["Ap12"],
        "ap_3_-36": target_m2["Ap9"], "ap_3_-39": target_m2["Ap6"], "ap_3_-42": target_m2["Ap3"], "ap_3_-45": target_m2["Ap0"],
        "ap_3_-48": target_m3["Ap21"], "ap_3_-51": target_m3["Ap18"], "ap_3_-54": target_m3["Ap15"], "ap_3_-57": target_m3["Ap12"],
        "f107_1944_0": target["Lst81_Adj"], "f107_24_-24": target_m2["F10.7_Adj"]
    }
    return data

if __name__ == "__main__":
    epoch_str = "2019 DECEMBER 25 00:00:00 (UTC)"
    # print(df)
    df = read_raw_data("workspace/data/raw/atmosphere/SpaceWeather-All-v1.2.txt")
    msis_idx = get_msis_index(epoch_str, df)
    data = get_data(df, msis_idx)
    print(data)
