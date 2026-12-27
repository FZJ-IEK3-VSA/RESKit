# Lazily import PVLib
import importlib
import json
import numbers
import os
import warnings
from collections import OrderedDict
from os.path import isfile
from types import FunctionType
from typing import Any

import geokit as gk
import numpy as np
import pandas as pd
from scipy.interpolate import RectBivariateSpline

from ...util.paths import as_path_string, is_path_like
from ...workflow_manager import WorkflowManager, location_blocks

# from reskit import solarpower
from .. import core as rk_solar_core

"""

Importing required packages.

"""


class LazyLoader:
    def __init__(self, lib_name):
        """
        LazyLoader is a utility class which postpones the "real" importing of the desired module until the time when it is actually needed
        """
        self.lib_name = lib_name
        self._mod = None

    def __getattr__(self, name):
        if self._mod is None:
            self._mod = importlib.import_module(self.lib_name)
        return getattr(self._mod, name)


pvlib = LazyLoader("pvlib")


def _solar_position(
    times: pd.DatetimeIndex,
    lat: np.ndarray,
    lon: np.ndarray,
    elev: np.ndarray,
    pressure: np.ndarray,
    temperature: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Azimuth and apparent zenith, in degrees, as (time, placement) arrays.

    The same result as pvlib.solarposition.spa_python() with its defaults (delta_t=67 s,
    atmos_refract=0.5667) called placement by placement, but with far less computation:

    - The SPA's time-only part -- Earth's heliocentric position, nutation, the Sun's right
      ascension and declination, sidereal time, i.e. nearly all of its cost -- is computed
      once instead of once per placement.
    - Placements at the same location, i.e. with equal lat, lon and elev, share one solar
      position. It is computed with the pressure and temperature of the first of them.
      Round the coordinates beforehand to let nearby placements share it.

    pvlib.spa's own functions are used for both parts, broadcast over (time, location).
    The locations go in blocks, and each block's solar position is copied to its placements
    in blocks of time steps (both from location_blocks()), so that the temporary arrays stay
    small however many placements share a location.

    Parameters
    ----------
    times : pd.DatetimeIndex
        The time steps. Timezone-aware times are converted correctly; naive times are
        taken to be UTC, as pvlib does.
    lat : np.ndarray
        Latitude of each placement in degrees, shape (n_placements,)
    lon : np.ndarray
        Longitude of each placement in degrees (east positive), shape (n_placements,)
    elev : np.ndarray
        Elevation of each placement above sea level in m, shape (n_placements,)
    pressure : np.ndarray
        Surface air pressure in Pa, shape (n_times, n_placements)
    temperature : np.ndarray
        Surface air temperature in degC, shape (n_times, n_placements)

    Returns
    -------
    azimuth : np.ndarray
        Topocentric azimuth of the Sun in degrees, measured eastward from north,
        shape (n_times, n_placements)
    zenith : np.ndarray
        Apparent (refraction-corrected) zenith angle of the Sun in degrees,
        shape (n_times, n_placements)

    Notes
    -----
    pvlib.spa is reloaded without numba if it was compiled with it, since the numba
    versions of its functions accept scalars only. This is a side effect on the imported
    module, and it is not undone afterwards.

    The pressure and temperature only enter through the atmospheric refraction correction,
    so using the weather of a single placement for all placements at one location changes
    the result very little.
    """
    # one solar position per location, with the weather of the first placement at it
    coordinates = np.column_stack([lat, lon, elev])
    unique_coordinates, first_placement_of_location, location_of_placement = np.unique(
        coordinates, axis=0, return_index=True, return_inverse=True
    )
    location_lat, location_lon, location_elev = unique_coordinates.T
    # numpy 2.0.0 returns the inverse as a column for axis=0
    location_of_placement = np.ravel(location_of_placement)

    # the placements ordered by location, so that the placements at a block of locations
    # are one contiguous run, found by a binary search instead of a pass over all placements
    placement_order = np.argsort(location_of_placement, kind="stable")
    sorted_location_of_placement = location_of_placement[placement_order]

    spa = importlib.import_module("pvlib.spa")
    if spa.USE_NUMBA:
        # Something (e.g. get_solarposition(method="nrel_numba") in the CSP workflow) has
        # recompiled pvlib.spa with numba, whose functions take scalars only. Reload it as
        # numpy, as spa_python(how="numpy") does.
        os.environ["PVLIB_USE_NUMBA"] = "0"
        try:
            spa = importlib.reload(spa)
        finally:
            del os.environ["PVLIB_USE_NUMBA"]
    delta_t, atmos_refract = 67.0, 0.5667

    # the time-only part, as columns to broadcast against the locations
    if times.tz is not None:
        epoch = pd.Timestamp("1970-01-01", tz="UTC").tz_convert(times.tz)
    else:
        epoch = pd.Timestamp("1970-01-01")
    unixtime = np.asarray((times - epoch) / pd.Timedelta("1s"))
    (R,) = spa.solar_position_numpy(unixtime, 0, 0, 0, 0, 0, delta_t, atmos_refract, 1, esd=True)
    v, alpha, delta = spa.solar_position_numpy(unixtime, 0, 0, 0, 0, 0, delta_t, atmos_refract, 1, sst=True)
    R, v, alpha, delta = (np.asarray(x)[:, None] for x in (R, v, alpha, delta))
    xi = spa.equatorial_horizontal_parallax(R)

    # the location-dependent part, as in pvlib.spa.solar_position_numpy
    azimuth = np.empty(pressure.shape)
    zenith = np.empty(pressure.shape)
    time_step_count = len(times)
    location_count = len(unique_coordinates)
    for location_block in location_blocks(time_step_count, location_count):
        block_lat = location_lat[None, location_block]
        block_lon = location_lon[None, location_block]
        block_elev = location_elev[None, location_block]

        # the weather of the first placement of each location in the block
        block_weather_placements = first_placement_of_location[location_block]
        block_pressure_pa = pressure[:, block_weather_placements]
        block_pressure = block_pressure_pa / 100  # SPA wants millibars
        block_temperature = temperature[:, block_weather_placements]

        H = spa.local_hour_angle(v, block_lon, alpha)
        u = spa.uterm(block_lat)
        x = spa.xterm(u, block_lat, block_elev)
        y = spa.yterm(u, block_lat, block_elev)
        delta_alpha = spa.parallax_sun_right_ascension(x, xi, H, delta)
        delta_prime = spa.topocentric_sun_declination(delta, x, y, xi, delta_alpha, H)
        H_prime = spa.topocentric_local_hour_angle(H, delta_alpha)
        e0 = spa.topocentric_elevation_angle_without_atmosphere(block_lat, delta_prime, H_prime)
        delta_e = spa.atmospheric_refraction_correction(block_pressure, block_temperature, e0, atmos_refract)
        block_elevation = spa.topocentric_elevation_angle(e0, delta_e)
        block_zenith = spa.topocentric_zenith_angle(block_elevation)
        astronomers_azimuth = spa.topocentric_astronomers_azimuth(H_prime, delta_prime, block_lat)
        block_azimuth = spa.topocentric_azimuth_angle(astronomers_azimuth)

        # every placement at one of the locations in the block
        block_bounds = [location_block.start, location_block.stop]
        run_start, run_stop = np.searchsorted(sorted_location_of_placement, block_bounds)
        placements_in_block = placement_order[run_start:run_stop]
        locations_of_placements_in_block = sorted_location_of_placement[run_start:run_stop]
        block_columns = locations_of_placements_in_block - location_block.start
        # The copy makes a temporary (time, placement) array, which would be as large as the
        # output if many placements share the block's locations, so it goes in blocks of time
        # steps (location_blocks() splits its second argument). Whole rows are also faster
        # to write than blocks of columns.
        placement_count_in_block = len(placements_in_block)
        for time_block in location_blocks(placement_count_in_block, time_step_count):
            zenith[time_block, placements_in_block] = block_zenith[time_block, block_columns]
            azimuth[time_block, placements_in_block] = block_azimuth[time_block, block_columns]
    return azimuth, zenith


class SolarWorkflowManager(WorkflowManager):
    def __init__(self, placements):
        """

        __init_(self, placements)

        Initialization of an instance of the generic SolarWorkflowManager class.

        Parameters
        ----------
        placements : pandas Dataframe
                     The locations that the simulation should be run for.
                     Columns must include "lon", "lat"

        Returns
        -------
        SolarWorkflorManager

        """
        # Do basic workflow construction
        super().__init__(placements)
        self._time_sel_ = None
        self._time_index_ = None
        self.module = None

    def estimate_tilt_from_latitude(self, convention):
        """

        estimate_tilt_from_latitude(self, convention)

        Estimates the tilt of the solar panels based on the latitude of the placements of the instance.

        Parameters
        ----------
        convention : str, optional
                     The calculation method used to suggest system tilts.
                     Only "Ryberg2020" is accepted.
                     To get more information check out reskit.solar.location_to_tilt for more information.



        Returns
        -------
        Returns a reference to the invoking SolarWorkflowManager object

        """
        self.placements["tilt"] = rk_solar_core.system_design.location_to_tilt(self.locs, convention=convention)
        return self

    def estimate_azimuth_from_latitude(self):
        """

        estimate_azimuth_from_latitude(self)

        Estimates the azimuth of the placements of the instance.
        For a positive latitude the azimuth is set to 180.
        For a negative latitude the azimuth is set to 0.

        Parameters
        ----------
        None

        Returns
        -------
        Returns a reference to the invoking SolarWorkflowManager object

        """
        self.placements["azimuth"] = 180
        self.placements.loc[self.locs.lats < 0, "azimuth"] = 0

        return self

    def apply_elevation(self, elev, fallback_elev=0):
        """

        apply_elevation(self)

        Adds an elevation (name: 'elev') column to the placements data frame.

        Parameters
        ----------
        elev: str, pathlib.Path, int, iterable
            If a string or a Path is given it must be a path to a rasterfile including the elevations.
            If an iterable is given it has to include the elevations at each location and be
            of equal length to self.placements dataframe.
            If an integer is given, it will be applied to all locations equally.

        fallback_elev: int, optional
            The fallback value that will be used in case that elev is a raster path and the
            extraction of the elevation from raster fails (applied only to no-data locations).
            By default 0.

        Returns
        -------
        Returns a reference to the invoking SolarWorkflowManager object

        """
        assert isinstance(fallback_elev, int), f"'fallback_elev' must be an integer elevantion in [m]."
        if elev is None and "elev" in self.placements.columns:
            # elevation is already an attribute in the placements dataframe, do nothing if no external elev given
            pass
        elif elev is None:
            # we don't have given elevation info, neither as elev arg nor in placements dataframe column
            # set all values to fallback
            self.placements["elev"] = np.array([fallback_elev] * len(self.locs))
        elif is_path_like(elev):
            # assume we have an elevation raster path
            clipped_elev = self.ext.pad(0.5).rasterMosaic(as_path_string(elev))
            if clipped_elev is None:
                _elevs = np.array([np.nan] * len(self.locs))
            else:
                _elevs = gk.raster.interpolateValues(clipped_elev, self.locs)
                if np.isnan(_elevs).any():
                    # if getting values fails, it could be because of interpolation method
                    # replace by 'near' interpolation
                    _elevs_near = gk.raster.interpolateValues(clipped_elev, self.locs, mode="near")
                    _elevs[np.isnan(_elevs)] = _elevs_near[np.isnan(_elevs)]
            if np.isnan(_elevs).any():
                # if we still have nans, replace nans by fallback value
                _elevs[np.isnan(_elevs)] = (np.ones(shape=_elevs.shape) * fallback_elev)[np.isnan(_elevs)]
            self.placements["elev"] = _elevs
        else:
            # try to just set elev as new column, works with scalars and iterables, and check if we have numeric values
            try:
                self.placements["elev"] = elev
                assert all([isinstance(x, numbers.Number) for x in self.placements["elev"]])
            except:
                # else rise a type error
                raise TypeError(
                    f"'elev' must be given as a path to a raster file or an integer or an iterable thereof with equal length to the dataframe length."
                )

        return self

    def determine_solar_position(
        self,
        lon_rounding: int = 1,
        lat_rounding: int = 1,
        elev_rounding: int = -2,
    ) -> "SolarWorkflowManager":
        """

        determine_solar_position(self, lon_rounding=1, lat_rounding=1, elev_rounding=-2)

        Calculates azimuth and apparent zenith for each location with NREL's Solar Position
        Algorithm (SPA), as pvlib.solarposition.spa_python() [1] does.
        Adds azimuth and apparent zenit to the sim_data dictionary.

        Locations are rounded, and locations that round to the same point share one solar
        position, computed with the surface pressure and air temperature of the first of them.
        The part of the algorithm that depends only on time is computed once for all locations;
        see _solar_position().


        Parameters
        ----------
        lon_rounding: int, optional
                      Decimal places that the longitude should be rounded to. Default is 1.

        lat_rounding: int, optional
                      Decimal places that the latitude should be rounded to. Default is 1.

        elev_rounding: int, optional
                      Decimal places that the elevation should be rounded to. Default is -2.

        Returns
        -------
        Returns a reference to the invoking SolarWorkflowManager object

        Notes
        -----
        Required columns in the placements dataframe to use this functions are 'lon', 'lat' and 'elev'.
        Required data in the sim_data dictionary are 'surface_pressure' and 'surface_air_temperature'.

        References
        ----------
        [1] https://pvlib-python.readthedocs.io/en/stable/generated/pvlib.solarposition.spa_python.html

        [2] I. Reda and A. Andreas, Solar position algorithm for solar
            radiation applications. Solar Energy, vol. 76, no. 5, pp. 577-589, 2004.

        [3] I. Reda and A. Andreas, Corrigendum to Solar position algorithm for
            solar radiation applications. Solar Energy, vol. 81, no. 6, p. 838,
            2007.

        [4] USNO delta T:
            http://www.usno.navy.mil/USNO/earth-orientation/eo-products/long-term


        """
        assert "lon" in self.placements.columns
        assert "lat" in self.placements.columns
        assert "elev" in self.placements.columns
        assert "surface_pressure" in self.sim_data
        assert "surface_air_temperature" in self.sim_data

        # placements that round to the same location share one solar position
        lon = np.round(self.placements["lon"].values.astype(float), lon_rounding)
        lat = np.round(self.placements["lat"].values.astype(float), lat_rounding)
        elev = np.round(self.placements["elev"].values.astype(float), elev_rounding)
        pressure = self.sim_data["surface_pressure"]
        temperature = self.sim_data["surface_air_temperature"]

        # make sure that no input is nan to avoid very hard-to-understand errors later on
        assert not any(np.isnan(x).any() for x in (lat, lon, elev, pressure, temperature)), (
            "Arguments for the solar position may not be NaN."
        )

        azimuth, zenith = _solar_position(self.time_index, lat, lon, elev, pressure, temperature)
        self.sim_data["solar_azimuth"] = azimuth
        self.sim_data["apparent_solar_zenith"] = zenith

        assert not np.isnan(self.sim_data["solar_azimuth"]).any()
        assert not np.isnan(self.sim_data["apparent_solar_zenith"]).any()

        return self

    def filter_positive_solar_elevation(self):
        """

        filter_positive_solar_elevation(self)

        Filters positive solar elevations so that future operations are only executed for time steps when the sun is above (or at least near-to) the horizon


        Parameters
        ----------
        None

        Returns
        -------
        Returns a reference to the invoking SolarWorkflowManager object

        Notes
        -----
        Required data in the sim_data dictionary are 'apparent_solar_zenith'.



        """
        if self._time_sel_ is not None:
            warnings.warn("Filtering already applied, skipping...")
            return self
        assert "apparent_solar_zenith" in self.sim_data

        self._time_sel_ = (self.sim_data["apparent_solar_zenith"] < 95).any(axis=1)

        for key in self.sim_data.keys():
            self.sim_data[key] = self.sim_data[key][self._time_sel_, :]

        self._time_index_ = self.time_index[self._time_sel_]
        self._set_sim_shape()

        return self

    def determine_extra_terrestrial_irradiance(self, **kwargs):
        """

        determine_extra_terrestrial_irradiance(self, **kwargs)

        Determines extra terrestrial irradiance using the pvlib.irradiance.get_extra_radiation() function [1].

        Parameters
        ----------
        None

        Returns
        -------
        Returns a reference to the invoking SolarWorkflowManager object.


        References
        ----------
        [1] https://pvlib-python.readthedocs.io/en/stable/generated/pvlib.irradiance.get_extra_radiation.html

        [2]	M. Reno, C. Hansen, and J. Stein, “Global Horizontal Irradiance Clear Sky Models: Implementation and Analysis”, Sandia National Laboratories, SAND2012-2389, 2012.

        [3]	<https://web.archive.org/web/20230529210255/http://solardat.uoregon.edu/SolarRadiationBasics.html>, Eqs. SR1 and SR2
        (the UO SRML moved to solardata.uoregon.edu and dropped this page; the
        archived copy is cited because it carries the numbered equations)

        [4]	Partridge, G. W. and Platt, C. M. R. 1976. Radiative Processes in Meteorology and Climatology.

        [5]	Duffie, J. A. and Beckman, W. A. 1991. Solar Engineering of Thermal Processes, 2nd edn. J. Wiley and Sons, New York.

        [6]	ASCE, 2005. The ASCE Standardized Reference Evapotranspiration Equation, Environmental and Water Resources Institute of the American Civil Engineers, Ed. R. G. Allen et al.

        """
        dni_extra = pvlib.irradiance.get_extra_radiation(self._time_index_, **kwargs).values

        shape = len(self._time_index_), self.locs.count
        self.sim_data["extra_terrestrial_irradiance"] = np.broadcast_to(dni_extra.reshape((shape[0], 1)), shape)

        return self

    def determine_air_mass(self, model="kastenyoung1989"):
        """

        determine_air_mass(self, model='kastenyoung1989')

        Determines air mass using the pvlib function pvlib.atmosphere.get_relative_airmass() [1].


        Parameters
        ----------
        model: str, optional
               default 'kastenyoung1989' [1]

               'simple' - secant(apparent zenith angle) - Note that this gives -inf at zenith=90 [2]
               'kasten1966' - See reference [2] - requires apparent sun zenith [2]
               'youngirvine1967' - See reference [3] - requires true sun zenith [2]
               'kastenyoung1989' - See reference [4] - requires apparent sun zenith [2]
               'gueymard1993' - See reference [5] - requires apparent sun zenith [2]
               'young1994' - See reference [6] - requires true sun zenith [2]
               'pickering2002' - See reference [7] - requires apparent sun zenith [2]



        Returns
        -------
        Nothing is returned.

        Notes
        -----
        Required data in the sim_data dictionary are 'apparent_solar_zenith'.



        References
        ----------
        [1] https://pvlib-python.readthedocs.io/en/stable/generated/pvlib.atmosphere.get_relative_airmass.html

        [2]	Fritz Kasten. “A New Table and Approximation Formula for the Relative Optical Air Mass”. Technical Report 136, Hanover, N.H.: U.S. Army Material Command, CRREL.

        [3]	A. T. Young and W. M. Irvine, “Multicolor Photoelectric Photometry of the Brighter Planets,” The Astronomical Journal, vol. 72, pp. 945-950, 1967.

        [4]	Fritz Kasten and Andrew Young. “Revised optical air mass tables and approximation formula”. Applied Optics 28:4735-4738

        [5]	C. Gueymard, “Critical analysis and performance assessment of clear sky solar irradiance models using theoretical and measured data,” Solar Energy, vol. 51, pp. 121-138, 1993.

        [6]	A. T. Young, “AIR-MASS AND REFRACTION,” Applied Optics, vol. 33, pp. 1108-1110, Feb 1994.

        [7]	Keith A. Pickering. “The Ancient Star Catalog”. DIO 12:1, 20,

        [8]	Matthew J. Reno, Clifford W. Hansen and Joshua S. Stein, “Global Horizontal Irradiance Clear Sky Models: Implementation and Analysis” Sandia Report, (2012).


        """
        assert "apparent_solar_zenith" in self.sim_data

        # 29 because that what the function seems to max out at as zenith approaches 90
        self.sim_data["air_mass"] = np.full_like(self.sim_data["apparent_solar_zenith"], 29)

        s = self.sim_data["apparent_solar_zenith"] < 90
        self.sim_data["air_mass"][s] = pvlib.atmosphere.get_relative_airmass(
            self.sim_data["apparent_solar_zenith"][s], model=model
        )

    def apply_DIRINT_model(self, use_pressure=False, use_dew_temperature=False):
        """

        apply_DIRINT_model(self, use_pressure=False, use_dew_temperature=False)

        Determines direct normal irradiance (DNI) using the pvlib.irradiance.dirint() function [1].


        Parameters
        ----------
        use_pressure: boolian, optional
                      Default: False

        use_dew_temperature: boolian, optional
                             Default: False

        Returns
        -------
        Returns a reference to the invoking SolarWorkflowManager object.

        Notes
        -----
        Required data in the sim_data dictionary are 'global_horizontal_irradiance', 'surface_pressure',
        'surface_dew_temperature', 'apparent_solar_zenith', 'air_mass' and 'extra_terrestrial_irradiance'.

        References
        ----------
        [1] https://pvlib-python.readthedocs.io/en/stable/generated/pvlib.irradiance.dirint.html

        [2]	Perez, R., P. Ineichen, E. Maxwell, R. Seals and A. Zelenka, (1992). “Dynamic Global-to-Direct Irradiance Conversion Models”. ASHRAE Transactions-Research Series, pp. 354-369

        [3]	Maxwell, E. L., “A Quasi-Physical Model for Converting Hourly Global Horizontal to Direct Normal Insolation”, Technical Report No. SERI/TR-215-3087, Golden, CO: Solar Energy Research Institute, 1987.


        """
        assert "global_horizontal_irradiance" in self.sim_data
        assert "surface_pressure" in self.sim_data
        assert "surface_dew_temperature" in self.sim_data
        assert "apparent_solar_zenith" in self.sim_data
        assert "air_mass" in self.sim_data
        assert "extra_terrestrial_irradiance" in self.sim_data

        # self.sim_data["direct_normal_irradiance"] = solarpower.myDirint(
        #     ghi=self.sim_data['global_horizontal_irradiance'],
        #     zenith=self.sim_data["apparent_solar_zenith"],
        #     pressure=self.sim_data["surface_pressure"],
        #     amRel=self.sim_data["air_mass"],
        #     I0=self.sim_data["extra_terrestrial_irradiance"],
        #     temp_dew=self.sim_data["surface_dew_temperature"],
        #     use_delta_kt_prime=True,)

        use_pressure = True
        use_dew_temperature = True

        g = self.sim_data["global_horizontal_irradiance"]
        z = self.sim_data["apparent_solar_zenith"]
        p = self.sim_data["surface_pressure"] if use_pressure else None
        td = self.sim_data["surface_dew_temperature"] if use_dew_temperature else None

        # one call per location: DIRINT compares the clearness index of each time step with the
        # previous and the next one, so its input must be the time series of a single location
        dni = np.empty(self._sim_shape_)
        for i in range(self.locs.count):
            dni[:, i] = pvlib.irradiance.dirint(
                ghi=g[:, i],
                solar_zenith=z[:, i],
                times=self._time_index_,
                pressure=p[:, i] if use_pressure else None,
                temp_dew=td[:, i] if use_dew_temperature else None,
            ).fillna(0)
        self.sim_data["direct_normal_irradiance"] = dni

        return self

    def diffuse_horizontal_irradiance_from_trigonometry(self):
        """

        diffuse_horizontal_irradiance_from_trigonometry(self)

        Calculates the diffuse horizontal irradiance from global horizontal irradiance, direct normal irradiance and apparent zenith.

        [TODO: Add a simple equation such as the one given in 'direct_normal_irradiance_from_trigonometry']

        Parameters
        ----------
        None

        Returns
        -------
        Returns a reference to the invoking SolarWorkflowManager object.

        Notes
        -----
        Required data in the sim_data dictionary are 'global_horizontal_irradiance', 'direct_normal_irradiance' and
        'apparent_solar_zenith'.

        """
        assert "global_horizontal_irradiance" in self.sim_data
        assert "direct_normal_irradiance" in self.sim_data
        assert "apparent_solar_zenith" in self.sim_data

        ghi = self.sim_data["global_horizontal_irradiance"]
        dni = self.sim_data["direct_normal_irradiance"]
        elev = np.radians(90 - self.sim_data["apparent_solar_zenith"])

        self.sim_data["diffuse_horizontal_irradiance"] = ghi - dni * np.sin(elev)
        self.sim_data["diffuse_horizontal_irradiance"][self.sim_data["diffuse_horizontal_irradiance"] < 0] = 0

        return self

    def direct_normal_irradiance_from_trigonometry(self):
        """

        direct_normal_irradiance_from_trigonometry(self):

        Parameters
        ----------
        None

        Returns
        -------
        Returns a reference to the invoking SolarWorkflowManager object.

        Notes
        -----
        Required columns in the placements dataframe to use this functions are 'lon', 'lat' and 'elev'.
        Required data in the sim_data dictionary are 'direct_horizontal_irradiance' and 'apparent_solar_zenith'.

        Calculates the direct normal irradiance from the following equation:
            .. math:: dir_nor_irr = dir_hor_irr / cos( solar_zenith )

            Where:
            dir_nor_irr  -> The direct irradiance on the normal plane
            dir_hor_irr  -> The direct irradiance on the horizontal plane
            solar_zenith -> The solar zenith angle in radians

        """
        # TODO: This can also cover the case when we know GHI & DiffHI
        assert "direct_horizontal_irradiance" in self.sim_data
        assert "apparent_solar_zenith" in self.sim_data

        dni_flat = self.sim_data["direct_horizontal_irradiance"]
        zen = np.radians(self.sim_data["apparent_solar_zenith"])

        self.sim_data["direct_normal_irradiance"] = dni_flat / np.maximum(np.cos(zen), 0.2)

        # catch outliners from zero division
        index_out = (dni_flat < 25) & (np.cos(zen) < 0.05)
        self.sim_data["direct_normal_irradiance"][index_out] = 0

        index_out = (dni_flat < 25) & (np.cos(zen) < 0.05)
        self.sim_data["direct_normal_irradiance"][index_out] = 0

        sel = ~np.isfinite(self.sim_data["direct_normal_irradiance"])
        sel = np.logical_or(sel, self.sim_data["direct_normal_irradiance"] < 0)
        sel = np.logical_or(sel, self.sim_data["direct_normal_irradiance"] > 1600)

        self.sim_data["direct_normal_irradiance"][sel] = 0

        return self

    def permit_single_axis_tracking(self, max_angle=90, backtrack=True, gcr=2.0 / 7.0):
        """

        permit_single_axis_tracking(self, max_angle=90, backtrack=True, gcr=2.0 / 7.0)

        Permits single axis tracking in the simulation using the pvlib.tracking.singleaxis() function [1].


        Parameters
        ----------
        max_angle: float, optional
                   default 90
                   A value denoting the maximum rotation angle, in decimal degrees, of the one-axis tracker from its horizontal position
                   (horizontal if axis_tilt = 0). A max_angle of 90 degrees allows the tracker to rotate to a vertical position to point the
                   panel towards a horizon. max_angle of 180 degrees allows for full rotation [1].

        backtrack: bool, optional
                   default True
                   Controls whether the tracker has the capability to “backtrack” to avoid row-to-row shading.
                   False denotes no backtrack capability. True denotes backtrack capability [1].

        gcr:       float, optional
                   default 2.0/7.0
                   A value denoting the ground coverage ratio of a tracker system which utilizes backtracking; i.e. the ratio between the
                   PV array surface area to total ground area. A tracker system with modules 2 meters wide, centered on the tracking axis,
                   with 6 meters between the tracking axes has a gcr of 2/6=0.333. If gcr is not provided, a gcr of 2/7 is default. gcr must be <=1 [1].


        Returns
        -------
        Returns a reference to the invoking SolarWorkflowManager object.

        Notes
        -----
        Required columns in the placements dataframe to use this functions are 'lon', 'lat', 'elev', 'tilt' and 'azimuth'.
        Required data in the sim_data dictionary are 'apparent_solar_zenith' and 'solar_azimuth'.

        References
        ----------
        [1] https://wholmgren-pvlib-python-new.readthedocs.io/en/doc-reorg2/generated/tracking/pvlib.tracking.singleaxis.html

        [2]	Lorenzo, E et al., 2011, “Tracking and back-tracking”, Prog. in Photovoltaics: Research and Applications, v. 19, pp. 747-753.

        """
        """See pvlib.tracking.singleaxis for parameter info"""
        assert "apparent_solar_zenith" in self.sim_data
        assert "solar_azimuth" in self.sim_data
        assert "tilt" in self.placements.columns
        assert "azimuth" in self.placements.columns

        self.register_workflow_parameter("tracking_mode", "single_axis")
        self.register_workflow_parameter("tracking_max_angle", max_angle)
        self.register_workflow_parameter("tracking_backtrack", backtrack)
        self.register_workflow_parameter("tracking_gcr", gcr)

        system_tilt = np.empty(self._sim_shape_)
        system_azimuth = np.empty(self._sim_shape_)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            for i in range(self.locs.count):
                placement = self.placements.iloc[i]

                tmp = pvlib.tracking.singleaxis(
                    # positional: pvlib renamed the azimuth argument of singleaxis() in 0.13.1
                    pd.Series(
                        self.sim_data["apparent_solar_zenith"][:, i],
                        index=self._time_index_,
                    ),
                    pd.Series(self.sim_data["solar_azimuth"][:, i], index=self._time_index_),
                    # self.placements['tilt'].values,
                    axis_tilt=placement.tilt,
                    # self.placements['azimuth'].values,
                    axis_azimuth=placement.azimuth,
                    max_angle=max_angle,
                    backtrack=backtrack,
                    gcr=gcr,
                )

                system_tilt[:, i] = tmp["surface_tilt"].values
                system_azimuth[:, i] = tmp["surface_azimuth"].values

                # fix nan values. Why are they there???
                s = np.isnan(system_tilt[:, i])
                system_tilt[s, i] = placement.tilt

                s = np.isnan(system_azimuth[:, i])
                system_azimuth[s, i] = placement.azimuth

        self.sim_data["system_tilt"] = system_tilt
        self.sim_data["system_azimuth"] = system_azimuth

        return self

    def determine_angle_of_incidence(self):
        """

        determine_angle_of_incidence(self)

        Determines the angle of incidence [TODO: credit the PVLib function as you've done in previous examples].

        Parameters
        ----------
        None

        Returns
        -------
        Returns a reference to the invoking SolarWorkflowManager object.

        Notes
        -----
        Required data in the sim_data dictionary are 'apparent_solar_zenith' and 'solar_azimuth'.

        """
        """tracking can be: 'fixed' or 'singleaxis'"""
        assert "apparent_solar_zenith" in self.sim_data
        assert "solar_azimuth" in self.sim_data

        azimuth = self.sim_data.get("system_azimuth", self.placements["azimuth"].values)
        tilt = self.sim_data.get("system_tilt", self.placements["tilt"].values)

        self.sim_data["angle_of_incidence"] = np.nan_to_num(
            pvlib.irradiance.aoi(
                tilt,
                azimuth,
                self.sim_data["apparent_solar_zenith"],
                self.sim_data["solar_azimuth"],
            ),
            0,
        )

        return self

    def estimate_plane_of_array_irradiances(
        self,
        transposition_model: str = "perez",
        albedo: float | np.ndarray = 0.25,
        **kwargs: Any,
    ) -> "SolarWorkflowManager":
        """
        estimate_plane_of_array_irradiances(self, transposition_model="perez", albedo=0.25, **kwargs)

        Estimates the plane of array irradiance using the pvlib.irradiance.get_total_irradiance() function [1].


        Parameters
        ----------
        transportion_model: str, optional
                            default "perez"

        albedo: numeric, optional
                default 0.25
                Surface albedo [1].

        Returns
        -------
        Returns a reference to the invoking SolarWorkflowManager object.

        Notes
        -----
        Required data in the sim_data dictionary are 'apparent_solar_zenith', 'solar_azimuth', 'direct_normal_irradiance',
        'global_horizontal_irradiance', 'diffuse_horizontal_irradiance', 'extra_terrestrial_irradiance' and 'air_mass'.

        References
        ----------
        [1] https://pvlib-python.readthedocs.io/en/stable/generated/pvlib.irradiance.get_total_irradiance.html

        """
        assert "apparent_solar_zenith" in self.sim_data
        assert "solar_azimuth" in self.sim_data
        assert "direct_normal_irradiance" in self.sim_data
        assert "global_horizontal_irradiance" in self.sim_data
        assert "diffuse_horizontal_irradiance" in self.sim_data
        assert "extra_terrestrial_irradiance" in self.sim_data
        assert "air_mass" in self.sim_data

        azimuth = self.sim_data.get("system_azimuth", self.placements["azimuth"].values)
        tilt = self.sim_data.get("system_tilt", self.placements["tilt"].values)

        # block by block: the transposition models create many temporaries of the size of their inputs
        time_series_shape = self.sim_data["apparent_solar_zenith"].shape
        poa_values: dict[str, np.ndarray] = {}
        for location_block in location_blocks(*time_series_shape):
            if np.ndim(albedo):
                block_albedo = albedo[..., location_block]
            else:
                block_albedo = albedo
            block_tilt = tilt[..., location_block]
            block_azimuth = azimuth[..., location_block]
            block_solar_zenith = self.sim_data["apparent_solar_zenith"][:, location_block]
            block_solar_azimuth = self.sim_data["solar_azimuth"][:, location_block]
            block_dni = self.sim_data["direct_normal_irradiance"][:, location_block]
            block_ghi = self.sim_data["global_horizontal_irradiance"][:, location_block]
            block_dhi = self.sim_data["diffuse_horizontal_irradiance"][:, location_block]
            block_dni_extra = self.sim_data["extra_terrestrial_irradiance"][:, location_block]
            block_airmass = self.sim_data["air_mass"][:, location_block]

            block_poa = pvlib.irradiance.get_total_irradiance(
                surface_tilt=block_tilt,
                surface_azimuth=block_azimuth,
                solar_zenith=block_solar_zenith,
                solar_azimuth=block_solar_azimuth,
                dni=block_dni,
                ghi=block_ghi,
                dhi=block_dhi,
                dni_extra=block_dni_extra,
                airmass=block_airmass,
                albedo=block_albedo,
                model=transposition_model,
                **kwargs,
            )

            for poa_name in block_poa.keys():
                # This should set: 'poa_global', 'poa_direct', 'poa_diffuse', 'poa_sky_diffuse', and 'poa_ground_diffuse'

                block_poa_values = block_poa[poa_name]
                is_nan = np.isnan(block_poa_values)
                block_poa_values[is_nan] = 0

                if poa_name not in poa_values:
                    poa_values[poa_name] = np.empty(time_series_shape, dtype=block_poa_values.dtype)
                poa_array = poa_values[poa_name]
                poa_array[:, location_block] = block_poa_values

        self.sim_data.update(poa_values)

        self._fix_bad_plane_of_array_values()

        return self

    def _fix_bad_plane_of_array_values(self) -> None:
        bad_poa = self.sim_data["poa_global"] >= 1600
        if (bad_poa).any():
            # POA is super big, but this only happens when elevation angles are approximately
            # zero (sin effect), so it should be okay to just set the POA to zero as well
            poa_names = ("poa_global", "poa_direct", "poa_diffuse", "poa_sky_diffuse", "poa_ground_diffuse")
            for poa_name in poa_names:
                self.sim_data[poa_name][bad_poa] = 0

    def cell_temperature_from_sapm(self, mounting="glass_open_rack"):
        """
        cell_temperature_from_sapm(self, mounting="glass_open_rack")

        Calculates the cell temperature based on the pvlib.temperature.sapm_cell() function [1].


        Parameters
        ----------
        mounting: str
                  Options:
                  "glass_open_rack" [1]
                  "glass_close_roof" [1]
                  "polymer_open_rack" [1]
                  "polymer_insulated_back" [1]

        Returns
        -------
        Returns a reference to the invoking SolarWorkflowManager object.

        Notes
        -----
        Required data in the sim_data dictionary are 'surface_wind_speed', 'surface_air_temperature' and 'poa_global'.

        References
        ----------
        [1] https://pvlib-python.readthedocs.io/en/stable/generated/pvlib.temperature.sapm_cell.html


        """
        assert "surface_wind_speed" in self.sim_data
        assert "surface_air_temperature" in self.sim_data
        assert "poa_global" in self.sim_data

        if mounting == "glass_open_rack":
            a, b, dT = -3.47, -0.0594, 3
        elif mounting == "glass_close_roof":
            a, b, dT = -2.98, -0.0471, 1
        elif mounting == "polymer_open_rack":
            a, b, dT = -3.56, -0.075, 3
        elif mounting == "polymer_insulated_back":
            a, b, dT = -2.81, -0.0455, 0
        else:
            raise RuntimeError(
                "mounting not one of: 'glass_open_rack', 'glass_close_roof', 'polymer_open_rack', or 'polymer_insulated_back'"
            )

        self.sim_data["cell_temperature"] = pvlib.temperature.sapm_cell(
            self.sim_data["poa_global"],
            self.sim_data["surface_air_temperature"],
            self.sim_data["surface_wind_speed"],
            a=a,
            b=b,
            deltaT=dT,
            irrad_ref=1000,
        )

        return self

    def apply_angle_of_incidence_losses_to_poa(self) -> "SolarWorkflowManager":
        """
        apply_angle_of_incidence_losses_to_poa(self)

        Applies the angle of incidence losses to the plane-of-array irradiance using the pvlib.pvsystem.iam.physical() function [1].

        Parameters
        ----------
        None

        Returns
        -------
        Returns a reference to the invoking SolarWorkflowManager object.

        Notes
        -----
        Required data in the sim_data dictionary are 'poa_direct', 'poa_ground_diffuse' and 'poa_sky_diffuse'.

        References
        ----------
        [1] https://pvlib-python.readthedocs.io/en/stable/generated/pvlib.iam.physical.html


        """
        assert "poa_direct" in self.sim_data
        assert "poa_ground_diffuse" in self.sim_data
        assert "poa_sky_diffuse" in self.sim_data

        tilt = self.sim_data.get("system_tilt", self.placements["tilt"].values)

        # block by block: iam.physical creates several temporaries of the size of its input
        poa_shape = self.sim_data["poa_direct"].shape
        for location_block in location_blocks(*poa_shape):
            block_tilt = tilt[..., location_block]

            block_angle_of_incidence = self.sim_data["angle_of_incidence"][:, location_block]
            direct_iam = pvlib.pvsystem.iam.physical(
                aoi=block_angle_of_incidence,
                n=1.526,  # PVLIB v0.7.2 default
                K=4.0,  # PVLIB v0.7.2 default
                L=0.002,  # PVLIB v0.7.2 default
            )
            self.sim_data["poa_direct"][:, location_block] *= direct_iam

            # Effective angle of incidence values from "Solar-Engineering-of-Thermal-Processes-4th-Edition"
            ground_tilt_term = 0.5788 * block_tilt
            ground_tilt_squared_term = 0.002693 * np.power(block_tilt, 2)
            ground_diffuse_aoi = 90 - ground_tilt_term + ground_tilt_squared_term
            ground_diffuse_iam = pvlib.pvsystem.iam.physical(
                aoi=ground_diffuse_aoi,
                n=1.526,  # PVLIB v0.7.2 default
                K=4.0,  # PVLIB v0.7.2 default
                L=0.002,  # PVLIB v0.7.2 default
            )
            self.sim_data["poa_ground_diffuse"][:, location_block] *= ground_diffuse_iam

            sky_tilt_term = 0.1388 * block_tilt
            sky_tilt_squared_term = 0.001497 * np.power(block_tilt, 2)
            sky_diffuse_aoi = 59.7 - sky_tilt_term + sky_tilt_squared_term
            sky_diffuse_iam = pvlib.pvsystem.iam.physical(
                aoi=sky_diffuse_aoi,
                n=1.526,  # PVLIB v0.7.2 default
                K=4.0,  # PVLIB v0.7.2 default
                L=0.002,  # PVLIB v0.7.2 default
            )
            self.sim_data["poa_sky_diffuse"][:, location_block] *= sky_diffuse_iam

        # into the existing arrays (as written by estimate_plane_of_array_irradiances()), if any
        ground_diffuse = self.sim_data["poa_ground_diffuse"]
        sky_diffuse = self.sim_data["poa_sky_diffuse"]
        existing_diffuse = self.sim_data.get("poa_diffuse")
        self.sim_data["poa_diffuse"] = np.add(ground_diffuse, sky_diffuse, out=existing_diffuse)

        direct = self.sim_data["poa_direct"]
        diffuse = self.sim_data["poa_diffuse"]
        existing_global = self.sim_data.get("poa_global")
        self.sim_data["poa_global"] = np.add(direct, diffuse, out=existing_global)

        assert (self.sim_data["poa_global"] < 1600).all(), "POA is too large"

        return self

    def configure_cec_module(
        self,
        module="WINAICO WSx-240P6",
        tech_year=2050,
    ):
        """
        configure_cec_module(self, module="WINAICO WSx-240P6")

        Configures CEC of a module based on the outputs of the pvlib.pvsystem.retrieve_sam() function [1].

        Parameters
        ----------
        module: str or dict
            Must be one of:
                * A module found in the pvlib.pvsystem.retrieve_sam("CECMod") database
                * "WINAICO WSx-240P6" -> Good for open-field applications
                * "LG Electronics LG370Q1C-A5" -> Good for rooftop applications
                * A dict containing a set of module parameters, including:
                    T_NOCT, A_c, N_s, I_sc_ref, V_oc_ref, I_mp_ref, V_mp_ref, alpha_sc,
                    beta_oc, a_ref, I_L_ref, I_o_ref, R_s, R_sh_ref, Adjust, gamma_r, PTC
        tech_year : int, optional
            If given in combination with the projected module str names "WINAICO WSx-240P6" or
            "LG Electronics LG370Q1C-A5", the effifiency will be scaled linearly to the given
            year. Must then be between year of market comparison in analysis (2019) and 2050.
            Will be ignored when non-projected existing module names or specific parameters
            are given, can then be None. By default 2050.

        Returns
        -------
        Returns a reference to the invoking SolarWorkflowManager object

        References
        ----------
        [1] https://pvlib-python.readthedocs.io/en/stable/generated/pvlib.pvsystem.retrieve_sam.html


        """

        def _interpolate_module_params(projected_module, original_module_name, tech_year, start_year):
            if not isinstance(tech_year, int):
                raise TypeError(f"tech_year must be an integer when projected module is selected")
            # avoid extrapolations
            if not start_year <= tech_year <= 2050:
                raise ValueError(f"tech_year must be between {start_year} and 2050 (max. projection) for this module")

            # get the original (unprojected) module parameters
            db = pvlib.pvsystem.retrieve_sam("CECMod")
            original_module = getattr(db, original_module_name)
            # scale module parameters to tech_year
            # object dtype: the module parameters also hold strings, e.g. BIPV="N"
            module = pd.Series(index=projected_module.index, dtype="object")
            for param, val_proj in zip(projected_module.index, projected_module):
                if param == "Date":
                    module[param] = str(tech_year)
                elif param in ["Version"]:
                    # ignore, set dummy nan
                    module[param] = np.nan
                elif isinstance(val_proj, (int, float, np.integer)):
                    module[param] = original_module[param] + (val_proj - original_module[param]) * (
                        tech_year - start_year
                    ) / (2050 - start_year)
                else:
                    assert val_proj == original_module[param], (
                        f"parameter '{param}' is not the same for original ({original_module[param]}) and projected ({val_proj}) modules"
                    )
                    module[param] = val_proj

            return module

        if isinstance(module, str):
            self.register_workflow_parameter("module_name", module)

            if module == "WINAICO WSx-240P6":
                # define projected module parameters
                module_2050 = pd.Series(
                    dict(
                        BIPV="N",
                        Date="6/2/2014",
                        T_NOCT=43,
                        A_c=1.663,
                        N_s=60,
                        I_sc_ref=8.41,
                        V_oc_ref=37.12,
                        I_mp_ref=7.96,
                        V_mp_ref=30.2,
                        alpha_sc=0.001164,
                        beta_oc=-0.12357,
                        a_ref=1.6704,
                        I_L_ref=8.961,
                        I_o_ref=1.66e-11,
                        R_s=0.405,
                        R_sh_ref=326.74,
                        Adjust=4.747,
                        gamma_r=-0.383,
                        Version="NRELv1",
                        PTC=220.2,
                        Technology="Multi-c-Si",
                    )
                )

                # scale module parameters to tech_year
                module = _interpolate_module_params(
                    projected_module=module_2050,
                    original_module_name="WINAICO_WSx_240P6",
                    tech_year=tech_year,
                    start_year=2019,
                )

                module.name = "WINAICO WSx-240P6"

            elif module == "LG Electronics LG370Q1C-A5":
                # define projected module parameters
                module_2050 = pd.Series(
                    dict(
                        BIPV="N",
                        Date="12/14/2016",
                        T_NOCT=45.7,
                        A_c=1.673,
                        N_s=60,
                        I_sc_ref=10.82,
                        V_oc_ref=42.8,
                        I_mp_ref=10.01,
                        V_mp_ref=37,
                        alpha_sc=0.003246,
                        beta_oc=-0.10272,
                        a_ref=1.5532,
                        I_L_ref=10.829,
                        I_o_ref=1.12e-11,
                        R_s=0.079,
                        R_sh_ref=92.96,
                        Adjust=14,
                        gamma_r=-0.32,
                        Version="NRELv1",
                        PTC=347.2,
                        Technology="Mono-c-Si",
                    )
                )

                # scale module parameters to tech_year
                module = _interpolate_module_params(
                    projected_module=module_2050,
                    original_module_name="LG_Electronics_Inc__LG370Q1C_A5",
                    tech_year=tech_year,
                    start_year=2019,
                )

                module.name = "LG Electronics LG370Q1C-A5"

            elif isinstance(module, str):
                if tech_year is not None:
                    warnings.warn(
                        f"NOTE: The tech_year argument is ignored when a specific module is given. Set tech_year to None to silence this warning."
                    )
                # Extract module parameters
                db = pvlib.pvsystem.retrieve_sam("CECMod")
                try:
                    module = getattr(db, module)
                except:
                    raise RuntimeError("The module '{}' is not in the CEC database".format(module))
        else:
            if tech_year is not None:
                print(f"NOTE: The tech_year argument is ignored when specific module parameters are given.")
            module = pd.Series(module)
            assert "T_NOCT" in module.index
            assert "A_c" in module.index
            assert "N_s" in module.index
            assert "I_sc_ref" in module.index
            assert "V_oc_ref" in module.index
            assert "I_mp_ref" in module.index
            assert "V_mp_ref" in module.index
            assert "alpha_sc" in module.index
            assert "beta_oc" in module.index
            assert "a_ref" in module.index
            assert "I_L_ref" in module.index
            assert "I_o_ref" in module.index
            assert "R_s" in module.index
            assert "R_sh_ref" in module.index
            assert "Adjust" in module.index
            assert "gamma_r" in module.index
            assert "PTC" in module.index

            try:
                module_desc = json.dumps(module)
            except:
                module_desc = "user-configured"
            self.register_workflow_parameter("module_desc", module_desc)

        # # Check if we need to add the Desoto parameters
        # # defaults for EgRef and dEgdT taken from the note in the docstring for
        # #  'pvlib.pvsystem.calcparams_desoto'
        # if not "EgRef" in module:
        #     module['EgRef'] = 1.121
        # if not "dEgdT" in module:
        #     module['dEgdT'] = -0.0002677

        self.module = module

        return self

    def simulate_with_interpolated_single_diode_approximation(
        self,
        module="WINAICO WSx-240P6",
        tech_year=2050,
    ):
        """
        simulate_with_interpolated_single_diode_approximation(self, module="WINAICO WSx-240P6")

        Does the simulation with an interpolated single diode approximation using the pvlib.pvsystem.calcparams_desoto() [1] function and the
        pvlib.pvsystem.singlediode() [2] function.


        Parameters
        ----------
        module: str
            Must be one of:
                * A module found in the pvlib.pvsystem.retrieve_sam("CECMod") database
                * "WINAICO WSx-240P6" -> Good for open-field applications
                * "LG Electronics LG370Q1C-A5" -> Good for rooftop applications
        tech_year : int, optional
            If given in combination with the projected module str names "WINAICO WSx-240P6" or
            "LG Electronics LG370Q1C-A5", the effifiency will be scaled linearly to the given
            year. Must then be between year of market comparison in analysis (2019) and 2050.
            Will be ignored when non-projected existing module names or specific parameters
            are given, can then be None. By default 2050.

        Returns
        -------
        Returns a reference to the invoking SolarWorkflowManager object.

        Notes
        -----
        Required columns in the placements dataframe to use this functions are 'lon', 'lat', 'elev', 'tilt' and 'azimuth'.
        Required data in the sim_data dictionary are 'poa_global' and 'cell_temperature'.

        References
        ----------
        [1] https://pvlib-python.readthedocs.io/en/stable/generated/pvlib.pvsystem.calcparams_desoto.html

        [2] https://pvlib-python.readthedocs.io/en/stable/generated/pvlib.pvsystem.singlediode.html

        [3]	(1, 2) W. De Soto et al., “Improvement and validation of a model for photovoltaic array performance”, Solar Energy, vol 80, pp. 78-88, 2006.

        [4]	System Advisor Model web page. https://sam.nrel.gov.

        [5]	A. Dobos, “An Improved Coefficient Calculator for the California Energy Commission 6 Parameter Photovoltaic Module Model”, Journal of Solar Energy Engineering, vol 134, 2012.

        [6]	O. Madelung, “Semiconductors: Data Handbook, 3rd ed.” ISBN 3-540-40488-0

        [7]	S.R. Wenham, M.A. Green, M.E. Watt, “Applied Photovoltaics” ISBN 0 86758 909 4

        [8]	A. Jain, A. Kapoor, “Exact analytical solutions of the parameters of real solar cells using Lambert W-function”, Solar Energy Materials and Solar Cells, 81 (2004) 269-277.

        [9]	D. King et al, “Sandia Photovoltaic Array Performance Model”, SAND2004-3535, Sandia National Laboratories, Albuquerque, NM

        [10]	“Computer simulation of the effects of electrical mismatches in photovoltaic cell interconnection circuits” JW Bishop, Solar Cell (1988) https://doi.org/10.1016/0379-6787(88)90059-2

        """
        """
        TODO: Make it work with multiple module definitions
        """
        assert "poa_global" in self.sim_data
        assert "cell_temperature" in self.sim_data

        self.configure_cec_module(module, tech_year)

        sel = self.sim_data["poa_global"] > 0

        poa = self.sim_data["poa_global"][sel]
        cell_temp = self.sim_data["cell_temperature"][sel]

        # Use RectBivariateSpline to speed up simulation, but at the cost of accuracy (should still be >99.996%)
        maxpoa = np.nanmax(poa)

        _poa = np.concatenate(
            [
                np.logspace(-1, np.log10(maxpoa / 10), 20, endpoint=False),
                np.linspace(maxpoa / 10, maxpoa, 80),
            ]
        )
        _temp = np.linspace(cell_temp.min(), cell_temp.max(), 100)
        poaM, tempM = np.meshgrid(_poa, _temp)

        sotoParams = pvlib.pvsystem.calcparams_desoto(
            effective_irradiance=poaM.flatten(),
            temp_cell=tempM.flatten(),
            alpha_sc=self.module.alpha_sc,
            a_ref=self.module.a_ref,
            I_L_ref=self.module.I_L_ref,
            I_o_ref=self.module.I_o_ref,
            R_sh_ref=self.module.R_sh_ref,
            R_s=self.module.R_s,
            EgRef=1.121,  # PVLIB v0.7.2 Default
            dEgdT=-0.0002677,  # PVLIB v0.7.2 Default
            irrad_ref=1000,  # PVLIB v0.7.2 Default
            temp_ref=25,  # PVLIB v0.7.2 Default
        )

        photoCur, satCur, resSeries, resShunt, nNsVth = sotoParams
        gen = pvlib.pvsystem.singlediode(
            photocurrent=photoCur,
            saturation_current=satCur,
            resistance_series=resSeries,
            resistance_shunt=resShunt,
            nNsVth=nNsVth,
            method="lambertw",  # PVLIB v0.7.2 Default
        )

        interpolator = RectBivariateSpline(
            _temp,
            _poa,
            np.array(gen["p_mp"]).reshape(poaM.shape),
            kx=3,
            ky=3,  # np.array() since type changed between pvlib versions
        )
        self.sim_data["module_dc_power_at_mpp"] = np.zeros_like(self.sim_data["poa_global"])
        self.sim_data["module_dc_power_at_mpp"][sel] = interpolator(cell_temp, poa, grid=False)

        interpolator = RectBivariateSpline(
            _temp,
            _poa,
            np.array(gen["v_mp"]).reshape(poaM.shape),
            kx=3,
            ky=3,  # np.array() since type changed between pvlib versions
        )
        self.sim_data["module_dc_voltage_at_mpp"] = np.zeros_like(self.sim_data["poa_global"])
        self.sim_data["module_dc_voltage_at_mpp"][sel] = interpolator(cell_temp, poa, grid=False)

        self.sim_data["capacity_factor"] = self.sim_data["module_dc_power_at_mpp"] / (
            self.module.I_mp_ref * self.module.V_mp_ref
        )

        # Estimate total system generation
        if "capacity" in self.placements.columns:
            self.sim_data["total_system_generation"] = self.sim_data["capacity_factor"] * np.broadcast_to(
                self.placements.capacity, self._sim_shape_
            )

        if "modules_per_string" in self.placements.columns and "strings_per_inverter" in self.placements.columns:
            total_modules = (
                self.placements.modules_per_string
                * self.placements.strings_per_inverter
                * getattr(self.placements, "number_of_inverters", 1)
            )

            self.sim_data["total_system_generation"] = self.sim_data["module_dc_power_at_mpp"] * np.broadcast_to(
                total_modules, self._sim_shape_
            )

        return self

    def apply_inverter_losses(
        self,
        inverter,
        method="sandia",
    ):
        """
         apply_inverter_losses(self, inverter, method="sandia", )

         Applies inverter losses using the pvlib.pvsystem.snlinverter() function [1], the pvlib.pvsystem.retrieve_sam() function [2] and the
         pvlib.pvsystem.adrinverter() function [3].


        Parameters
        ----------
         inverter: str
                   Describes the inverter.
                   [TODO: Add a more detailed description following the example of 'configure_cec_module']
         method: str
                 Options:
                 "scandia"
                 "driesse"
                 Describes the used method to apply the inverter losses.

        Returns
        -------
         Returns a reference to the invoking SolarWorkflowManager object.

        Notes
        -----
         Required data in the sim_data dictionary are 'module_dc_power_at_mpp' and 'module_dc_voltage_at_mpp'.
         Required data in the placements dataframe are 'modules_per_string' and 'strings_per_inverter'.
         Cannot simultaneously provide 'capacity' and inverter-string parameters.


        References
        ----------
        [1] https://pvlib-python.readthedocs.io/en/stable/generated/pvlib.pvsystem.snlinverter.html

        [2] https://pvlib-python.readthedocs.io/en/stable/generated/pvlib.pvsystem.retrieve_sam.html

        [3] https://pvlib-python.readthedocs.io/en/stable/generated/pvlib.pvsystem.adrinverter.html

        [4]	SAND2007-5036, “Performance Model for Grid-Connected Photovoltaic Inverters by D. King, S. Gonzalez, G. Galbraith, W. Boyson

        [5]	System Advisor Model web page. https://sam.nrel.gov.

        [6]	Beyond the Curves: Modeling the Electrical Efficiency of Photovoltaic Inverters, PVSC 2008, Anton Driesse et. al.

        """
        """method can be: 'sandia' or 'driesse'

        TODO: Make it work with multiplt inverter definitions
        """

        assert "module_dc_power_at_mpp" in self.sim_data
        assert "module_dc_voltage_at_mpp" in self.sim_data
        assert hasattr(self, "module")
        assert "modules_per_string" in self.placements.columns
        assert "strings_per_inverter" in self.placements.columns
        assert not "capacity" in self.placements.columns, (
            "Cannot simultaneously provide 'capacity' and inverter-string parameters"
        )

        if method == "sandia":
            if isinstance(inverter, str):
                db = pvlib.pvsystem.retrieve_sam("SandiaInverter")
                inverter = getattr(db, inverter)

            self.sim_data["inverter_ac_power_at_mpp"] = pvlib.inverter.sandia(
                v_dc=self.sim_data["module_dc_voltage_at_mpp"]
                * np.broadcast_to(self.placements.modules_per_string, self._sim_shape_),
                p_dc=self.sim_data["module_dc_power_at_mpp"]
                * np.broadcast_to(
                    self.placements.modules_per_string * self.placements.strings_per_inverter,
                    self._sim_shape_,
                ),
                inverter=inverter,
            )

        elif method == "driesse":
            if isinstance(inverter, str):
                db = pvlib.pvsystem.retrieve_sam("CECInverter")
                inverter = getattr(db, inverter)

            self.sim_data["inverter_ac_power_at_mpp"] = pvlib.pvsystem.adrinverter(
                v_dc=self.sim_data["module_dc_voltage_at_mpp"]
                * np.broadcast_to(self.placements.modules_per_string, self._sim_shape_),
                p_dc=self.sim_data["module_dc_power_at_mpp"]
                * np.broadcast_to(
                    self.placements.modules_per_string * self.placements.strings_per_inverter,
                    self._sim_shape_,
                ),
                inverter=inverter,
            )

        number_of_inverters = getattr(self.placements, "number_of_inverters", 1)
        self.sim_data["total_system_generation"] = self.sim_data["inverter_ac_power_at_mpp"] * np.broadcast_to(
            number_of_inverters, self._sim_shape_
        )

        total_capacity = (
            self.module.I_mp_ref
            * self.module.V_mp_ref
            * self.placements.modules_per_string
            * self.placements.strings_per_inverter
            * number_of_inverters
        )

        self.sim_data["capacity_factor"] = self.sim_data["total_system_generation"] / np.broadcast_to(
            total_capacity, self._sim_shape_
        )

        return self

    def estimate_missing_params(self, elev, convention="Ryberg2020"):
        if not "tilt" in self.placements.columns:
            self.estimate_tilt_from_latitude(convention=convention)
        else:
            # make sure all placements have not Nan values
            placements_without_param = self.placements[self.placements.tilt.isna()]
            if not placements_without_param.empty:
                print(
                    f"Placements dataframe contains 'tilt' column yet not all placements have tilt values. Estimating based on convention={convention}"
                )
                _wf = SolarWorkflowManager(placements_without_param)
                _wf.estimate_tilt_from_latitude(convention=convention)
                self.placements.loc[_wf.placements.tilt.index, "tilt"] = _wf.placements.tilt.values

        if not "azimuth" in self.placements.columns:
            self.estimate_azimuth_from_latitude()
        else:
            # make sure all placements have not Nan values
            placements_without_param = self.placements[self.placements.azimuth.isna()]
            if not placements_without_param.empty:
                print(
                    f"Placements dataframe contains 'azimuth' column yet not all placements have azimuth values. Estimating."
                )
                _wf = SolarWorkflowManager(placements_without_param)
                _wf.estimate_azimuth_from_latitude()
                self.placements.loc[_wf.placements.azimuth.index, "azimuth"] = _wf.placements.azimuth.values

        if not "elev" in self.placements.columns:
            self.apply_elevation(elev)
        else:
            # make sure all placements have not Nan values
            placements_without_param = self.placements[self.placements.elev.isna()]
            if not placements_without_param.empty:
                print(
                    f"Placements dataframe contains 'elev' column yet not all placements have elev values. Estimating based on elev={elev}"
                )
                _wf = SolarWorkflowManager(placements_without_param)
                _wf.apply_elevation(elev)
                self.placements.loc[_wf.placements.elev.index, "elev"] = _wf.placements.elev.values

        return self
