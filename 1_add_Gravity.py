import os

import matplotlib.pyplot as plt
import numpy as np
# The path to the location of Basilisk
# Used to get the location of supporting data.
from Basilisk import __path__
# import FSW Algorithm related support
from Basilisk.simulation import GravityGradientEffector
# import simulation related support
from Basilisk.simulation import spacecraft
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

bskPath = __path__[0]
fileName = os.path.basename(os.path.splitext(__file__)[0])


def run(*, show_plots, save_csv, Inertia, Bc, mass, sigma_BNInit, omega_BN_BInit, simulation_timestpe, max_simulationTime, numDataPoints, orbit_data):
    """
    The scenarios can be run with the followings setups parameters:

    Args:
        show_plots (bool): Determines if the script should display plots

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
    simulationTimeStep = macros.sec2nano(simulation_timestpe)
    dynProcess.addTask(scSim.CreateNewTask(simTaskName, simulationTimeStep))

    #
    #   setup the simulation tasks/objects
    #

    # initialize spacecraft object and set properties
    scObject = spacecraft.Spacecraft()
    scObject.ModelTag = "spacecraftBody"
    # define the simulation inertia
    I = Inertia
    scObject.hub.mHub = mass  # kg - spacecraft mass
    scObject.hub.r_BcB_B = Bc  # m - position vector of body-fixed point B relative to CM
    scObject.hub.IHubPntBc_B = simHelpers.np2EigenMatrix3d(I)

    # add spacecraft object to the simulation process
    scSim.AddModelToTask(simTaskName, scObject)



    # clear prior gravitational body and SPICE setup definitions
    gravFactory = simIncludeGravBody.gravBodyFactory()

    # setup Earth Gravity Body
    earth = gravFactory.createEarth()
    earth.isCentralBody = True  # ensure this is the central gravitational body

    # attach gravity model to spacecraft
    gravFactory.addBodiesTo(scObject)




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




    scObject.hub.sigma_BNInit = sigma_BNInit
    scObject.hub.omega_BN_BInit = omega_BN_BInit  # rad/s - omega_BN_B

    samplingTime = simHelpers.samplingTime(
        simulationTime,
        simulationTimeStep,
        numDataPoints
    )
    scLog = scObject.scStateOutMsg.recorder(samplingTime)
    scSim.AddModelToTask(simTaskName, scLog)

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
    plt.tight_layout()

    plt.figure(2)

    for idx in range(3):
        plt.plot(
            timeLineSet,
            omegaBN[:, idx] * macros.R2D,
            color=simHelpers.getLineColor(idx, 3),
            label=rf'$\omega_{idx+1}$'
        )

    plt.legend()
    plt.xlabel("Time [min]")
    plt.ylabel("Angular Velocity [deg/s]")
    plt.tight_layout()

    plt.figure(3)

    eulerData = np.zeros((len(sigmaBN),3))

    for i in range(len(sigmaBN)):
        C_BN = rbk.MRP2C(sigmaBN[i,:])
        # C_NB = C_BN.T
        eulerData[i,:] = rbk.C2Euler321(C_BN) * macros.R2D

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
    plt.ylabel("Attitude Angle [deg]")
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

        "omega_1_deg_s" : omegaBN[:,0] * macros.R2D,
        "omega_2_deg_s" : omegaBN[:,1] * macros.R2D,
        "omega_3_deg_s" : omegaBN[:,2] * macros.R2D,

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
        "speed_m_s" : speed
    })
    if save_csv:
        df.to_csv(
            save_csv,
            index=False
        )
        print("CSV saved")

    return None


#
# This statement below ensures that the unit test scrip can be run as a
# stand-along python script
#
if __name__ == "__main__":
    sigma_init = rbk.euler3212MRP([
    1.0 * macros.D2R, # yaw
    1.0 * macros.D2R, # pitch
    0.0 * macros.D2R # roll
    ])
    orbit_data = {
        "n_rev_per_day" : 15.55741064,
        "e" : 0.0, # 離心率
        "i" : 97.0347, # 軌道傾斜角[deg]
        "Omega" : 0.0, # 昇交点赤経[deg]
        "omega" : 0.0, # 近点引数[deg]
        "f" : 0.0, # 真近点角[deg]
    }
    run(
        show_plots = True,  # show_plots
        save_csv = "workspace/compare test/2.csv", # csv_file_name
        Inertia =
        [1.69, 0., 0.
        ,0., 1.71, 0.
        ,0., 0., 1.56], # 慣性モーメント（テンソル）[kg m2]
        Bc = [[0.0], [0.0], [0.0]], # 重心位置[m]
        mass = 50.0, # 質量[kg]
        sigma_BNInit = sigma_init, # 初期MRP[-]
        omega_BN_BInit = [[0.0001 * macros.D2R], [0.0002 * macros.D2R], [0.0003 * macros.D2R]],  # 初期角速度[rad/s] - omega_BN_B
        simulation_timestpe = 0.1, # [s]
        max_simulationTime = macros.min2nano(1440.), # [ナノ病]
        numDataPoints = 1440, # number of Data Sampling Points[-]
        orbit_data = orbit_data
    )