import os
import sys
import csv
import datetime

import matplotlib.pyplot as plt
import numpy as np
# The path to the location of Basilisk
# Used to get the location of supporting data.
from Basilisk import __path__
# import FSW Algorithm related support
from Basilisk.simulation import GravityGradientEffector
# import simulation related support
from Basilisk.simulation import spacecraft
# import facet dynamic
from Basilisk.simulation import facetDragDynamicEffector
# import msisAtmosphere
from Basilisk.simulation import msisAtmosphere
import atmosphere as atm
# import SRP
from Basilisk.simulation import facetSRPDynamicEffector
# always import the Basilisk messaging support
from Basilisk.architecture import messaging
# import general simulation support files
from Basilisk.utilities import SimulationBaseClass
from Basilisk.utilities import macros
from Basilisk.utilities import orbitalMotion
from Basilisk.utilities import simIncludeGravBody
# attempt to import vizard
from Basilisk.utilities import vizSupport
from Basilisk.utilities import simHelpers

from Basilisk.utilities import RigidBodyKinematics as rbk

import pandas as pd
# import for msis daily update
from Basilisk.architecture import sysModel

from Basilisk.simulation import zeroWindModel

from Basilisk.simulation import eclipse

# temporary
from Basilisk.simulation import magneticFieldWMM
from Basilisk.simulation import extForceTorque
from Basilisk.utilities.supportDataTools.dataFetcher import get_path, DataFile

class MagneticTorqueEffector(sysModel.SysModel):
    """
    Residual magnetic dipole moment에 의한 자기 토크 계산 모듈.

    B_N : inertial frame magnetic field [T]
    B_B : body frame magnetic field [T]
    m_B : body frame residual magnetic dipole moment [A m^2]

    tau_B = m_B x B_B [N m]
    """

    def __init__(self, sc_state_msg, magnetic_field_msg, dipole_B):
        super(MagneticTorqueEffector, self).__init__()

        self.ModelTag = "MagneticTorqueEffector"

        self.scStateMsg = sc_state_msg
        self.magFieldMsg = magnetic_field_msg

        self.dipole_B = np.asarray(
            dipole_B, dtype=float
        ).reshape(3)

        self.extFT = extForceTorque.ExtForceTorque()
        self.extFT.ModelTag = "MagneticTorque"

        self.B_N = np.zeros(3)
        self.B_B = np.zeros(3)
        self.torque_B = np.zeros(3)

    def UpdateState(self, CurrentSimNanos):

        # Spacecraft state
        sc_state = self.scStateMsg.read()

        # WMM magnetic field output
        mag_data = self.magFieldMsg.read()

        # Attitude: MRP of B relative to N
        sigma_BN = np.asarray(
            sc_state.sigma_BN, dtype=float
        ).reshape(3)

        # Magnetic field in inertial frame [T]
        self.B_N = np.asarray(
            mag_data.magField_N, dtype=float
        ).reshape(3)

        # DCM [BN]: N frame -> B frame
        C_BN = rbk.MRP2C(sigma_BN)

        # Transform magnetic field into body frame
        self.B_B = C_BN @ self.B_N

        # Magnetic torque in body frame [N m]
        self.torque_B = np.cross(
            self.dipole_B,
            self.B_B
        )

        # Apply torque to spacecraft
        self.extFT.extTorquePntB_B = (
            self.torque_B.reshape(3, 1).tolist()
        )
# temporary

bskPath = __path__[0]
fileName = os.path.basename(os.path.splitext(__file__)[0])


def hill_dcm(r_N, v_N):
    """方向余弦行列 [HN] を返す（慣性系 N の成分を Hill(LVLH)系 H の成分に変換する）．

    すなわち  v_H = [HN] v_N ．行は順に
        i_r     : 動径方向（地心から衛星へ向かう向き＝天頂方向）
        i_theta : 軌道進行方向（i_h × i_r）
        i_h     : 軌道面法線方向（r × v の向き）

    Basilisk 側の同等関数に依存せず自前で計算しているのは，
    数式を明示してレビュー可能にするため．
    """
    r_N = np.asarray(r_N, dtype=float).flatten()
    v_N = np.asarray(v_N, dtype=float).flatten()

    i_r = r_N / np.linalg.norm(r_N)
    h = np.cross(r_N, v_N)
    i_h = h / np.linalg.norm(h)
    i_theta = np.cross(i_h, i_r)

    return np.array([i_r, i_theta, i_h])

class AtmosphereUpdater(sysModel.SysModel):
    def __init__(self, weather_data, msis_idx, swMsgList, start_date):
        super(AtmosphereUpdater, self).__init__()
        self.ModelTag = "AtmoUpdater"
        self.weather_data = weather_data
        self.msis_idx = msis_idx
        self.swMsgList = swMsgList
        # Epoch string -> datetime.date
        self.start_date = datetime.datetime.strptime(
            start_date, "%Y %B %d %H:%M:%S (UTC)"
        ).date()
        # 前回更新した時の日数を保持
        self.last_day = -1
        print("__init__ clear")

    def UpdateState(self, CurrentSimTime):
        # 現在のシミュレーション時間から経過日数を計算
        day_plus = int((CurrentSimTime * macros.NANO2HOUR) // 24)
        # 日数が変わった時のみデータを書き換える
        if day_plus > self.last_day:
            current_date = self.start_date + datetime.timedelta(days=day_plus)

            if current_date >= datetime.date(2025, 5, 5):
                target_date = current_date.replace(day=1)
                epoch = target_date.strftime("%Y %B %d")
                idx = atm.get_msis_index(epoch, self.weather_data)
            else:
                idx = self.msis_idx + day_plus

            sw_msg = atm.get_data(self.weather_data, idx)
            for c, val in enumerate(sw_msg.values()):
                swMsgData = messaging.SwDataMsgPayload(dataValue=val)
                self.swMsgList[c].write(swMsgData, CurrentSimTime)
            self.last_day = day_plus
            print(f"DEBUG: Atmosphere Updated at {CurrentSimTime * macros.NANO2HOUR / 24:.2f} days")


def run(*, start_date, weather_data, EGM, SPICE_Kernel, show_plots, save_csv, facet_data, dragCoeff, surface_optical_coefficients, Inertia, Bc, mass, sigma_BNInit, omega_BN_BInit, simulation_timestep, max_simulationTime, numDataPoints, orbit_data, altitude_limit, residual_dipole_B, attitude_frame="inertial"):
    """
    The scenarios can be run with the followings setups parameters:

    Args:
        show_plots (bool): Determines if the script should display plots
        attitude_frame (str): 初期姿勢・初期角速度をどの座標系基準で与えるか

            "inertial" : sigma_BNInit / omega_BN_BInit を慣性系 N 基準として
                         そのまま使う（慣性固定に近い姿勢運動を見る場合）．
            "lvlh"     : sigma_BNInit を LVLH(Hill)系からのずれ，
                         omega_BN_BInit を軌道角速度からのずれとして解釈する．
                         地球指向（nadir 指向）衛星の重力傾斜安定を見る場合はこちら．

    """

    # Create simulation variable names
    simTaskName = "simTask"
    simProcessName = "simProcess"

    #  Create a sim module as an empty container
    scSim = SimulationBaseClass.SimBaseClass()

    # set the simulation time variable used later on
    simulationTime = max_simulationTime

    #
    #  create the simulation process
    #
    dynProcess = scSim.CreateNewProcess(simProcessName)

    # create the dynamics task and specify the integration update time
    simulationTimeStep = macros.sec2nano(simulation_timestep)
    dynProcess.addTask(scSim.CreateNewTask(simTaskName, simulationTimeStep))


    #
    #  Initialize MSIS atmosphere model
    #
    atmo = msisAtmosphere.MsisAtmosphere()
    atmo.ModelTag = "MsisAtmo"

    # Read space-weather data
    try:
        msis_idx = atm.get_msis_index(start_date, weather_data)
    except IndexError:
        print("start_dateを確かめる")
        sys.exit()
    sw_msg = atm.get_data(weather_data, msis_idx)

    swMsgList = []
    for c, val in enumerate(sw_msg.values()):
        swMsgData = messaging.SwDataMsgPayload(dataValue=val)
        swMsgList.append(
            messaging.SwDataMsg().write(swMsgData)
        )
        atmo.swDataInMsgs[c].subscribeTo(swMsgList[-1])

    # Schedule daily space-weather data updates
    atmoUpdater = AtmosphereUpdater(
        weather_data,
        msis_idx,
        swMsgList,
        start_date
    )
    atmoUpdateTaskName = "atmoUpdateTask"
    dynProcess.addTask(
        scSim.CreateNewTask(
            atmoUpdateTaskName,
            macros.hour2nano(1)
        )
    )
    scSim.AddModelToTask(
        atmoUpdateTaskName,
        atmoUpdater
    )

    #
    #   setup the simulation tasks/objects
    #

    # initialize spacecraft object and set properties
    scObject = spacecraft.Spacecraft()
    scObject.ModelTag = "spacecraftBody"
    # define the simulation inertia
    I = Inertia
    # NOTE: 重力傾斜トルク L = 3*mu/R^3 * (R_hat x I R_hat) は質量に依存しない．
    #       mass は並進運動（と Vizard 表示）にしか効かないため，姿勢結果には影響しない．
    scObject.hub.mHub = mass  # kg - spacecraft mass
    scObject.hub.r_BcB_B = Bc  # m - position vector of body-fixed point B relative to CM
    scObject.hub.IHubPntBc_B = simHelpers.np2EigenMatrix3d(I)

    # facet
    dragEffector = facetDragDynamicEffector.FacetDragDynamicEffector()
    dragEffector.ModelTag = "spacecraft_shape_effector"

    for facet in facet_data:
        area = facet[0]
        panel_location = [facet[1], facet[2], facet[3]]
        normal_vector = [facet[4], facet[5], facet[6]]
        dragEffector.addFacet(area, dragCoeff, normal_vector, panel_location)

    scObject.addDynamicEffector(dragEffector)

    # add spacecraft object to the simulation process
    scSim.AddModelToTask(simTaskName, scObject)

    # Connect spacecraft state to MSIS atmosphere model
    atmo.addSpacecraftToModel(scObject.scStateOutMsg)

    # Connect atmospheric density from MSIS to the drag effector
    dragEffector.atmoDensInMsg.subscribeTo(atmo.envOutMsgs[0])

    # Add MSIS atmosphere model to the simulation task
    scSim.AddModelToTask(simTaskName, atmo)

    # Schedule the drag effector to update atmospheric inputs
    scSim.AddModelToTask(simTaskName, dragEffector)


    # Gravity

    # clear prior gravitational body and SPICE setup definitions
    gravFactory = simIncludeGravBody.gravBodyFactory()

    # setup Earth Gravity Body
    earth = gravFactory.createEarth()
    earth.isCentralBody = True  # ensure this is the central gravitational body
    earth.useSphericalHarmonicsGravityModel(EGM["path"], EGM["order"])

    # 太陽と月生成 (三体引力 計算用)
    sun = gravFactory.createSun()
    moon = gravFactory.createMoon()

    # SPICE インタフェース設定
    spiceObject = gravFactory.createSpiceInterface(
        time = start_date
    )
    for path in SPICE_Kernel:
        spiceObject.loadSpiceKernel(path, "")
    spiceObject.zeroBase = "Earth"

    # Zero Wind Model
    windModel = zeroWindModel.ZeroWindModel()
    windModel.ModelTag = "ZeroWind"

    windModel.planetPosInMsg.subscribeTo(spiceObject.planetStateOutMsgs[0])
    windModel.addSpacecraftToModel(scObject.scStateOutMsg)
    scSim.AddModelToTask(simTaskName, windModel)
    dragEffector.windVelInMsg.subscribeTo(windModel.envOutMsgs[0])


    # attach gravity model to spacecraft
    gravFactory.addBodiesTo(scObject)
    scSim.AddModelToTask(simTaskName, spiceObject, -1)


    # Gravity Gradient Torque
    ggEff = GravityGradientEffector.GravityGradientEffector()
    ggEff.ModelTag = scObject.ModelTag
    scObject.addDynamicEffector(ggEff)
    scSim.AddModelToTask(simTaskName, ggEff)
    ggEff.addPlanetName(earth.planetName)

    # Solar Radiation Pressure (SRP)
    srpEffector = facetSRPDynamicEffector.FacetSRPDynamicEffector()
    srpEffector.ModelTag = "spacecraft_SRP"
    srpEffector.setNumFacets(len(facet_data))
    srpEffector.setNumArticulatedFacets(0)

    absorptionCoeff = surface_optical_coefficients["absorption"]
    specularCoeff = surface_optical_coefficients["specular"]
    diffuseCoeff = surface_optical_coefficients["diffuse"]

    # Register spacecraft facets for SRP
    for facet in facet_data:
        area = facet[0]
        panel_location = np.array(facet[1:4], dtype=float)
        normal_vector = np.array(facet[4:7], dtype=float)

        # facet frame F aligned with body frame B
        facetDcm_F0B = np.eye(3)
        rotation_axis_F = np.zeros(3)

        srpEffector.addFacet(
            area,
            facetDcm_F0B, # 各面の座標系の向き
            normal_vector, # 各面の法線ベクトル
            rotation_axis_F, # 各面の回転軸
            panel_location, # 中心かkら各面までの距離
            diffuseCoeff, # 各面の拡散反射係数
            specularCoeff # 各面の鏡面反射係数
        )
    # scObject.addDynamicEffector(srpEffector)
    # # print(gravFactory.spiceObject.planetFrames)
    # srpEffector.sunInMsg.subscribeTo(gravFactory.spiceObject.planetStateOutMsgs[1])

    # scSim.AddModelToTask(simTaskName, srpEffector)


    scObject.addDynamicEffector(srpEffector)

    # ----------------------------------------
    # Solar Radiation Pressure Sun Input
    # ----------------------------------------
    srpEffector.sunInMsg.subscribeTo(
        spiceObject.planetStateOutMsgs[1]
    )

    # ----------------------------------------
    # Eclipse Model
    # ----------------------------------------
    eclipseObject = eclipse.Eclipse()
    eclipseObject.ModelTag = "Eclipse"

    # Spacecraft State Input
    eclipseObject.addSpacecraftToModel(
        scObject.scStateOutMsg
    )

    # Earth State Input
    eclipseObject.addPlanetToModel(
        spiceObject.planetStateOutMsgs[0]
    )

    # Sun State Input
    eclipseObject.sunInMsg.subscribeTo(
        spiceObject.planetStateOutMsgs[1]
    )

    # Add Eclipse Model to Simulation
    scSim.AddModelToTask(
        simTaskName,
        eclipseObject
    )

    # Connect Eclipse Output to SRP Effector
    srpEffector.sunEclipseInMsg.subscribeTo(
        eclipseObject.eclipseOutMsgs[0]
    )

    # Add SRP Effector to Simulation
    scSim.AddModelToTask(
        simTaskName,
        srpEffector
    )


    # Orbit info
    oe = orbitalMotion.ClassicElements()
    n_rev_per_day = orbit_data["n_rev_per_day"]
    n_rad_per_sec = n_rev_per_day * 2.0 * np.pi / (24.0 * 3600.0)

    oe.a = (earth.mu / (n_rad_per_sec ** 2)) ** (1.0 / 3.0)  # meters

    oe.e = orbit_data["e"]
    oe.i = orbit_data["i"] * macros.D2R
    oe.Omega = orbit_data["Omega"] * macros.D2R
    oe.omega = orbit_data["omega"] * macros.D2R
    oe.f = orbit_data["f"] * macros.D2R

    rN, vN = orbitalMotion.elem2rv(earth.mu, oe)

    scObject.hub.r_CN_NInit = rN  # m   - r_CN_N
    scObject.hub.v_CN_NInit = vN  # m/s - v_CN_N




    #
    #   初期姿勢・初期角速度
    #
    #   Basilisk の hub.sigma_BNInit / omega_BN_BInit は必ず「慣性系 N 基準」なので，
    #   LVLH 基準で与えたい場合はここで慣性系基準に変換してから渡す．
    #
    sigma_use = np.asarray(sigma_BNInit, dtype=float).flatten()
    omega_use = np.asarray(omega_BN_BInit, dtype=float).flatten()

    if attitude_frame == "lvlh":
        # 入力 sigma_BNInit を「LVLH 系からのずれ」= C_BL と解釈する
        HN = hill_dcm(rN, vN)              # [HN] : N -> H(LVLH)
        C_BL = rbk.MRP2C(sigma_use)        # [BL] : L(=H) -> B
        C_BN = C_BL @ HN                   # [BN] : N -> B
        sigma_use = rbk.C2MRP(C_BN)

        # 地球指向を保つには軌道角速度分だけ回り続ける必要があるので，
        # omega_LN を B 系成分に直して上乗せする．
        n_orbit = np.sqrt(earth.mu / oe.a ** 3)        # 平均運動 [rad/s]
        omega_LN_L = np.array([0.0, 0.0, n_orbit])     # LVLH 系の第3軸 = 軌道面法線まわり
        omega_use = C_BL @ omega_LN_L + omega_use      # 入力は「軌道角速度からのずれ」
    elif attitude_frame != "inertial":
        raise ValueError(
            f"attitude_frame must be 'inertial' or 'lvlh', got {attitude_frame!r}"
        )

    scObject.hub.sigma_BNInit = sigma_use.reshape(3, 1).tolist()
    scObject.hub.omega_BN_BInit = omega_use.reshape(3, 1).tolist()  # rad/s - omega_BN_B

    # temporary
    # ============================================================
    # Magnetic Field Model (WMM)
    # ============================================================

    magModule = magneticFieldWMM.MagneticFieldWMM()
    magModule.ModelTag = "EarthMagneticField"

    # WMM coefficient file
    wmm_file = get_path(DataFile.MagneticFieldData.WMM)
    magModule.configureWMMFile(str(wmm_file))

    # Set epoch using simulation start date
    epochMsg = simHelpers.timeStringToGregorianUTCMsg(
        start_date
    )
    magModule.epochInMsg.subscribeTo(epochMsg)

    # Connect Earth position and orientation
    magModule.planetPosInMsg.subscribeTo(
        spiceObject.planetStateOutMsgs[0]
    )

    # Connect spacecraft state
    magModule.addSpacecraftToModel(
        scObject.scStateOutMsg
    )

    # Add WMM to simulation
    scSim.AddModelToTask(
        simTaskName,
        magModule
    )


    # ============================================================
    # Magnetic Torque Effector
    # ============================================================

    magneticTorque = MagneticTorqueEffector(
        sc_state_msg=scObject.scStateOutMsg,
        magnetic_field_msg=magModule.envOutMsgs[0],
        dipole_B=residual_dipole_B
    )

    # Attach external torque effector to spacecraft
    scObject.addDynamicEffector(
        magneticTorque.extFT
    )

    # Register torque calculation and application modules
    scSim.AddModelToTask(
        simTaskName,
        magneticTorque
    )

    scSim.AddModelToTask(
        simTaskName,
        magneticTorque.extFT
    )
    # temporary

    samplingTime = simHelpers.samplingTime(
        simulationTime,
        simulationTimeStep,
        numDataPoints
    )
    # MSIS 大気密度記録
    dataAtmoLog = atmo.envOutMsgs[0].recorder(samplingTime)
    scSim.AddModelToTask(simTaskName, dataAtmoLog)

    # temporary
    # ----------------------------------------
    # Altitude / NaN Termination Event
    # ----------------------------------------

    def checkTermination(sim):
        r = np.asarray(
            scObject.scStateOutMsg.read().r_CN_N,
            dtype=float
        )

        # # NaN or Inf 探知
        # if not np.all(np.isfinite(r)):
        #     print("[TERMINATION] Invalid spacecraft position detected.")
        #     print(r)
        #     return True
        # NaN or Inf detection
        if not np.all(np.isfinite(r)):
            print("================================")
            print("[TERMINATION] Invalid spacecraft position detected.")
            print(f"Position: {r}")
            print(f"Simulation time: {sim.TotalSim.CurrentNanos * macros.NANO2MIN / 1440:.6f} days")
            print("================================")
            return True

        # 高度計算
        altitude = np.linalg.norm(r) - earth.radEquator

        if altitude <= altitude_limit:
            print(
                f"[TERMINATION] Altitude limit reached: "
                f"{altitude / 1000:.2f} km"
            )
            return True

        return False


    scSim.createNewEvent(
        "altitudeLimit",
        simulationTimeStep,
        True,
        conditionFunction=checkTermination,
        terminal=True
    )
    # temporary

    # Record aerodynamic drag force
    dragLog = dragEffector.logger("forceExternal_B", samplingTime)
    dragTorqueLog = dragEffector.logger("torqueExternalPntB_B", samplingTime)
    scSim.AddModelToTask(simTaskName, dragLog)
    scSim.AddModelToTask(simTaskName, dragTorqueLog)

    srpForceLog = srpEffector.logger("forceExternal_B", samplingTime)
    srpTorqueLog = srpEffector.logger("torqueExternalPntB_B", samplingTime)

    scSim.AddModelToTask(simTaskName, srpForceLog)
    scSim.AddModelToTask(simTaskName, srpTorqueLog)

    # temporary
    # ============================================================
    # Magnetic Torque Logging
    # ============================================================

    magTorqueLog = magneticTorque.extFT.logger(
        "torqueExternalPntB_B",
        samplingTime
    )

    scSim.AddModelToTask(simTaskName, magTorqueLog)

    # ============================================================
    # Magnetic Field Logging
    # ============================================================

    magFieldLog = magModule.envOutMsgs[0].recorder(samplingTime)

    scSim.AddModelToTask(
        simTaskName,
        magFieldLog
    )
    # temporary
    
    scLog = scObject.scStateOutMsg.recorder(samplingTime)
    scSim.AddModelToTask(simTaskName, scLog)

    # Eclipse data logging
    eclipseLog = eclipseObject.eclipseOutMsgs[0].recorder(samplingTime)
    scSim.AddModelToTask(simTaskName, eclipseLog)


    # 重力傾斜トルクそのものを記録しておくと，実装の妥当性を直接確認できる．
    # 期待されるオーダーは |L| ~ 3 n^2 dI （本ケースでは約 5.8e-7 N m）．
    # メッセージ名が Basilisk のバージョンで異なる可能性があるため，
    # 失敗してもシミュレーション本体は走るようにしておく．
    ggLog = None
    try:
        ggLog = ggEff.gravityGradientOutMsg.recorder(samplingTime)
        scSim.AddModelToTask(simTaskName, ggLog)
    except Exception as e:  # noqa: BLE001 - ログ取得できなくても計算は継続させたい
        print(f"[warn] gravity gradient torque logging disabled: {e}")

    # if this scenario is to interface with the BSK Viz, uncomment the following lines
    if vizSupport.vizFound:
        viz = vizSupport.enableUnityVisualization(scSim, simTaskName, scObject
                                                  , modelDictionaryKeyList="6USat"
                                                  # , saveFile=fileName
                                                  )
        viz.settings.linesAndFramesLineWidth = 2
        viz.settings.spacecraftCSon = True

    #
    #   initialize Simulation
    #
    scSim.InitializeSimulation()

    #
    #   configure a simulation stop time and execute the simulation run
    #
    scSim.ConfigureStopTime(simulationTime)
    scSim.ExecuteSimulation()

    np.set_printoptions(precision=16)


    # Eclipse Shadow Factor
    eclipseData = np.asarray(eclipseLog.shadowFactor).flatten()

    srpForceData = srpForceLog.forceExternal_B
    srpTorqueData = srpTorqueLog.torqueExternalPntB_B

    # Aerodynamic Drag data
    dragForceData = np.asarray(dragLog.forceExternal_B)
    dragTorqueData = np.asarray(dragTorqueLog.torqueExternalPntB_B)

    # Force magnitude
    dragForceMagnitude = np.linalg.norm(dragForceData, axis=1)

    # Torque magnitude
    dragTorqueMagnitude = np.linalg.norm(dragTorqueData, axis=1)

    # temporary
    # Magnetic field data [T]
    magFieldData = np.asarray(
        magFieldLog.magField_N
    )

    # Magnetic torque data [N m]
    magTorqueData = np.asarray(
        magTorqueLog.torqueExternalPntB_B
    )

    # Magnetic field magnitude
    magFieldMagnitude = np.linalg.norm(
        magFieldData,
        axis=1
    )

    # Magnetic torque magnitude
    magTorqueMagnitude = np.linalg.norm(
        magTorqueData,
        axis=1
    )
    # temporary

    #
    #   plot the results
    #
    timeLineSet = scLog.times() * macros.NANO2MIN
    plt.close("all")  # clears out plots from earlier test runs

    sigmaBN = scLog.sigma_BN # 姿勢(MRP)：N座標系に対するB座標系の姿勢
    omegaBN = scLog.omega_BN_B # 角速度
    rCN = scLog.r_CN_N # 位置
    vCN = scLog.v_CN_N # 速度

    radius = np.linalg.norm(rCN, axis=1)
    speed = np.linalg.norm(vCN, axis=1)
    altitude = radius - earth.radEquator

    plt.figure(1)

    # NOTE: |sigma| > 1 になると Basilisk が shadow set に切り替えるため，
    #       この図には不連続なジャンプが現れる．これは仕様でありバグではない．
    #       姿勢角そのものを見たい場合は figure 3 のオイラー角を参照すること．
    for idx in range(3):
        plt.plot(
            timeLineSet,
            sigmaBN[:, idx],
            color = simHelpers.getLineColor(idx, 3),
            label = rf"$\sigma_{idx+1}$"
        )

    plt.legend()
    plt.xlabel("Time [min]")
    plt.ylabel("MRP")
    plt.grid(True)
    plt.tight_layout()

    # lvlh plot!!!!
    n_orbit = np.sqrt(earth.mu / oe.a ** 3)
    omega_LN_L = np.array([0.0, 0.0, n_orbit])

    omegaBL_data = np.zeros((len(sigmaBN), 3))
    eulerData = np.zeros((len(sigmaBN), 3))

    for i in range(len(sigmaBN)):
        C_BN = rbk.MRP2C(sigmaBN[i, :])
        HN = hill_dcm(rCN[i, :], vCN[i, :])
        C_BL = C_BN @ HN.T

        # 1. Euler cal
        C_euler = C_BL if attitude_frame == "lvlh" else C_BN
        eulerData[i, :] = rbk.C2Euler321(C_euler) * macros.R2D

        # 2. lvlh angular
        if attitude_frame == "lvlh":
            omega_BL_B = omegaBN[i, :] - (C_BL @ omega_LN_L)
        else:
            omega_BL_B = omegaBN[i, :] # when inertial, use original

        omegaBL_data[i, :] = omega_BL_B * macros.R2D


    plt.figure(2)
    label_prefix = "LVLH Relative " if attitude_frame == "lvlh" else ""

    for idx in range(3):
        plt.plot(
            timeLineSet,
            omegaBL_data[:, idx],
            color=simHelpers.getLineColor(idx, 3),
            label=rf'$\omega_{{BL, {idx+1}}}$'
        )

    plt.legend()
    plt.xlabel("Time [min]")
    plt.ylabel(f"{label_prefix}Angular Velocity [deg/s]")
    plt.grid(True)
    plt.tight_layout()

    plt.figure(3)

    eulerData = np.zeros((len(sigmaBN),3))

    # attitude_frame="lvlh" のときは LVLH 系に対する姿勢角（＝地球指向からのずれ）を出す．
    # "inertial" のときは従来どおり慣性系 N に対する姿勢角．
    for i in range(len(sigmaBN)):
        C = rbk.MRP2C(sigmaBN[i,:])                      # [BN]
        if attitude_frame == "lvlh":
            C = C @ hill_dcm(rCN[i, :], vCN[i, :]).T     # [BL] = [BN][HN]^T
        # C2Euler321 の戻り値は [yaw, pitch, roll] の順
        eulerData[i,:] = rbk.C2Euler321(C) * macros.R2D

    eulerRefLabel = "LVLH" if attitude_frame == "lvlh" else "Inertial"

    plt.plot(
        timeLineSet,
        eulerData[:, 2],
        label="Roll"
    )

    plt.plot(
        timeLineSet,
        eulerData[:, 1],
        label="Pitch"
    )

    plt.plot(
        timeLineSet,
        eulerData[:, 0],
        label="Yaw"
    )


    plt.xlabel("Time [min]")
    plt.ylabel(f"Attitude Angle w.r.t. {eulerRefLabel} [deg]")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.figure(4)

    for idx in range(3):
        plt.plot(
            timeLineSet,
            rCN[:, idx] / 1000.0,
            color=simHelpers.getLineColor(idx, 3),
            label=rf"$r_{idx+1}$"
        )

    plt.xlabel("Time [min]")
    plt.ylabel("Position [km]")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.figure(5)

    for idx in range(3):
        plt.plot(
            timeLineSet,
            vCN[:, idx],
            color=simHelpers.getLineColor(idx, 3),
            label=rf"$v_{idx+1}$"
        )

    plt.xlabel("Time [min]")
    plt.ylabel("Velocity [m/s]")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.figure(6)

    plt.plot(
        timeLineSet,
        altitude / 1000.0,
        label="Altitude"
    )

    plt.xlabel("Time [min]")
    plt.ylabel("Altitude [km]")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.figure(7)

    plt.plot(
        timeLineSet,
        speed,
        label="Speed"
    )

    plt.xlabel("Time [min]")
    plt.ylabel("Speed [m/s]")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    #
    #   Gravity gradient torque (記録できた場合のみ)
    #
    ggTorque = None
    if ggLog is not None:
        try:
            ggTorque = np.asarray(ggLog.gravityGradientTorque_B)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] could not read gravity gradient torque: {e}")

    if ggTorque is not None and ggTorque.size:
        plt.figure(8)

        for idx in range(3):
            plt.plot(
                timeLineSet,
                ggTorque[:, idx],
                color=simHelpers.getLineColor(idx, 3),
                label=rf"$L_{idx+1}$"
            )

        plt.xlabel("Time [min]")
        plt.ylabel("Gravity Gradient Torque [N m]")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

    # Atmospheric density plot
    density = np.asarray(dataAtmoLog.neutralDensity).flatten()

    
    plt.figure(9)

    plt.plot(
        timeLineSet,
        density,
        label="Atmospheric Density"
    )

    plt.xlabel("Time [min]")
    plt.ylabel("Atmospheric Density [kg/m^3]")
    plt.title("Atmospheric Density vs. Time")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    if show_plots:
        plt.show()

    # close the plots being saved off to avoid over-writing old and new figures
    plt.close("all")


    #
    #   export data to csv
    #

    time_min = scLog.times() * macros.NANO2MIN

    df = pd.DataFrame({
        "Time min" : time_min,

        "sigma_1" : sigmaBN[:,0],
        "sigma_2" : sigmaBN[:,1],
        "sigma_3" : sigmaBN[:,2],

        "omega_1_deg_s" : omegaBL_data[:,0],
        "omega_2_deg_s" : omegaBL_data[:,1],
        "omega_3_deg_s" : omegaBL_data[:,2],

        "Roll_deg" : eulerData[:, 2],
        "Pitch_deg" : eulerData[:, 1],
        "Yaw_deg" : eulerData[:, 0],

        "r_x_km" : rCN[:,0] / 1000.0,
        "r_y_km" : rCN[:,1] / 1000.0,
        "r_z_km" : rCN[:,2] / 1000.0,

        "v_x_m_s" : vCN[:,0],
        "v_y_m_s" : vCN[:,1],
        "v_z_m_s" : vCN[:,2],

        "radius_km" : radius / 1000.0,
        "altitude_km" : altitude / 1000.0,
        "speed_m_s" : speed,

        "Atmospheric_Density_kg_m3": density,

        "srp_force_1_N" : srpForceData[:, 0],
        "srp_force_2_N" : srpForceData[:, 1],
        "srp_force_3_N" : srpForceData[:, 2],

        "srp_torque_1_Nm" : srpTorqueData[:, 0],
        "srp_torque_2_Nm" : srpTorqueData[:, 1],
        "srp_torque_3_Nm" : srpTorqueData[:, 2],

        # Atmospheric Drag Force [N]
        "drag_force_x_N" : dragForceData[:, 0],
        "drag_force_y_N" : dragForceData[:, 1],
        "drag_force_z_N" : dragForceData[:, 2],

        # Atmospheric Drag Torque [N m]
        "drag_torque_x_Nm" : dragTorqueData[:, 0],
        "drag_torque_y_Nm" : dragTorqueData[:, 1],
        "drag_torque_z_Nm" : dragTorqueData[:, 2],

        # Magnitudes
        "drag_force_magnitude_N" : dragForceMagnitude,
        "drag_torque_magnitude_Nm" : dragTorqueMagnitude,

        # Eclipse
        "Eclipse_Shadow_Factor" : eclipseData,

        # temporary
        # Magnetic Field [T]
        "magnetic_field_x_T": magFieldData[:, 0],
        "magnetic_field_y_T": magFieldData[:, 1],
        "magnetic_field_z_T": magFieldData[:, 2],
        "magnetic_field_magnitude_T": magFieldMagnitude,

        # Magnetic Torque [N m]
        "magnetic_torque_x_Nm": magTorqueData[:, 0],
        "magnetic_torque_y_Nm": magTorqueData[:, 1],
        "magnetic_torque_z_Nm": magTorqueData[:, 2],
        "magnetic_torque_magnitude_Nm": magTorqueMagnitude,
        # temporary
    })

    if ggTorque is not None and ggTorque.size:
        df["L_gg_x_Nm"] = ggTorque[:, 0]
        df["L_gg_y_Nm"] = ggTorque[:, 1]
        df["L_gg_z_Nm"] = ggTorque[:, 2]

    if save_csv:
        # 出力先ディレクトリが無いと，長時間の計算が終わった最後に
        # FileNotFoundError で落ちてしまうため，ここで作っておく．
        out_dir = os.path.dirname(os.path.abspath(save_csv))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        df.to_csv(
            save_csv,
            index=False
        )

        parameters = {
            "start_date" : start_date,
            "attitude_frame" : attitude_frame,
            "EGM" : [EGM["path"], EGM["order"]],
            "SPICE_Kernel" : SPICE_Kernel,
            
            "facet_data" : facet_data,
            "mass" : mass,
            "Bc" : Bc,
            "Inertia" : Inertia,
            "dragCoeff" : dragCoeff,
            "sigma_BNInit" : sigma_BNInit,
            "omega_BN_BInit" : omega_BN_BInit,
            "surface_optical_coefficients" : surface_optical_coefficients,
            "residual_dipole_B" : residual_dipole_B,

            "orbit_data" : orbit_data,

            "altitude_limit" : altitude_limit,
            "max_simulationTime" : max_simulationTime,
            "simulation_timestep" : simulation_timestep,
            "numDataPoints" : numDataPoints,
        }
        with open("workspace/parameters.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            writer.writerow(["Parameter", "Value"])

            for key, value in parameters.items():
                writer.writerow([key, value])


        print(f"CSV saved: {os.path.abspath(save_csv)}")

    return df


#
# This statement below ensures that the unit test scrip can be run as a
# stand-along python script
#
if __name__ == "__main__":
    # ------------------------------------------------------------------
    # 慣性モーメントの軸配置について（重力傾斜安定の古典的条件）
    #
    #   Lagrange 安定領域:  I_pitch(軌道面法線) > I_roll(進行方向) > I_yaw(天底)
    #
    #   attitude_frame="inertial" の現行設定（Omega=0, omega=0, f=0, i=97.0347 deg）
    #   では t=0 において
    #       x_B -> 天底方向     (I = 1.69, 中間)
    #       y_B -> 軌道面法線   (I = 1.71, 最大)
    #       z_B -> 進行方向     (I = 1.56, 最小)
    #   となり，I_roll(1.56) < I_yaw(1.69) なのでピッチ方程式
    #       I_pitch * theta_dd + 3 n^2 (I_roll - I_yaw) * theta = 0
    #   の符号が反転し，ピッチは指数的に発散する（＝重力傾斜安定ではない）．
    #
    #   I = diag(1.69, 1.71, 1.56) を安定側で使うなら
    #       z_B(最小 1.56) -> 天底 / y_B(最大 1.71) -> 軌道面法線 / x_B(1.69) -> 進行方向
    #   となるように初期姿勢を組むこと．
    #
    #   そのときのピッチ微小振動の解析解:
    #       w_theta = n * sqrt(3 (I_roll - I_yaw) / I_pitch)
    #               = n * sqrt(3 * 0.13 / 1.71) = 0.4776 n
    #   n = 1.1314e-3 rad/s（軌道周期 5554 s, 高度約 398 km）より
    #       ピッチ libration 周期 ~ 11630 s ~ 194 min ~ 2.09 周回
    #   計算結果のピッチ周期がこの値に一致すれば実装は正しい．
    # ------------------------------------------------------------------

    start_date = "2022 JANUARY 01 00:00:00 (UTC)"
    weather_path = "workspace/data/raw/atmosphere/SW-Last5Years.csv"
    EGM = {
        "path" : "workspace/data/edited/gravity/EGM2008_4040.txt",
        "order" : 40
    }
    SPICE_Kernel = ["workspace/data/raw/SPICE/naif0012.tls",
                    "workspace/data/raw/SPICE/pck00011.tpc",
                    "workspace/data/raw/SPICE/de430.bsp"]
    try:
        weather_data = atm.read_raw_data(weather_path)
    except FileNotFoundError:
        print("weather_pathを確かめる")
        sys.exit()

    sigma_init = rbk.euler3212MRP([
        0.0 * macros.D2R, # yaw
        0.0 * macros.D2R, # pitch
        0.0 * macros.D2R # roll
    ])
    orbit_data = {
        "n_rev_per_day" : 14.9, #15.55741064,
        "e" : 0.0, # 離心率
        "i" : 40, # 軌道傾斜角[deg]
        "Omega" : 0.0, # 昇交点赤経[deg]
        "omega" : 0.0, # 近点引数[deg]
        "f" : 0.0, # 真近点角[deg]
    }
    # 6面体 facet形状定義
    t = 25e-6
    L = 2.5

    facet_data = [
        # 面積 | 中心から各面までの距離 | 中心から各面まで法線ベクトル

        # 表・裏面
        [L*L, 0.0, 0.0, t/2, 0.0, 0.0, 1.0],
        [L*L, 0.0, 0.0, -t/2, 0.0, 0.0, -1.0],

        # +X方面
        [L*t,  L/2,  0.0,  0.0,  1.0,  0.0,  0.0],
        # -X方面
        [L*t, -L/2,  0.0,  0.0, -1.0,  0.0,  0.0],

        # +Y方面
        [L*t,  0.0,  L/2,  0.0,  0.0,  1.0,  0.0],
        # -Y方面
        [L*t,  0.0, -L/2,  0.0,  0.0, -1.0,  0.0],
    ]
    # 光学的係数 SRP
    # aluminized polyimide
    # NASA CONTRACTOR REPORT - NASA CR-66114
    surface_optical_coefficients = {
        "absorption" : 0.127,
        "specular" : 0.823,
        "diffuse" : 0.005
    }

    run(
        start_date = start_date,
        weather_data = weather_data,
        EGM = EGM,
        SPICE_Kernel = SPICE_Kernel,
        show_plots = True,  # show_plots
        save_csv = "workspace/result.csv", # csv_file_name
        facet_data = facet_data,
        dragCoeff = 2.2, # 抗力係数
        surface_optical_coefficients =surface_optical_coefficients,
        Inertia =
        [37.5028, 0., 0.
        ,0., 37.5028, 0.
        ,0., 0., 75.0417], # 慣性モーメント（テンソル）[kg m2]
        Bc = [[0.00], [0.00], [0.00]], # 重心位置[m]
        mass = 72.04, # 質量[kg] ※重力傾斜トルクは質量に依存しないので姿勢結果には効かない
                     #             （Vizard の "6USat" 表示とは整合していない点に注意）
        sigma_BNInit = sigma_init, # 初期MRP[-]
        omega_BN_BInit = [[0.0 * macros.D2R], [0.0 * macros.D2R], [0.0 * macros.D2R]],  # 初期角速度[rad/s] - omega_BN_B
        simulation_timestep = 45, # [s] GGの時定数(>1000 s)に対し RK4 なら十分
        max_simulationTime = macros.min2nano(1440. * 365 * 5), # [ナノ秒]
        numDataPoints = 10000, # number of Data Sampling Points[-]
        orbit_data = orbit_data,
        altitude_limit = 100. * 1000., #[m]
        residual_dipole_B = [3e-4, 0.0, 0.0], # ???
        # "inertial": 上の初期値を慣性系 N 基準として解釈（慣性固定に近い運動）
        # "lvlh"    : 上の初期値を LVLH 系からのずれ＋軌道角速度からのずれとして解釈
        #             （地球指向衛星の重力傾斜安定を見たい場合はこちら）
        attitude_frame = "inertial"
    )