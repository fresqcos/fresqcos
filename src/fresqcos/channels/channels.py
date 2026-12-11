"""Module for defining different types of communication channels."""

from abc import ABC, abstractmethod
from enum import Enum

from fresqcos.channels.stations import Station, ReceiverStation, TransmitterStation
from fresqcos.channels.geometry import (
    slant_range_from_coordinates,
    compute_sec,
    zenith_angle_from_coordinates,
    slant_range_from_zenith_angle,
    compute_minimum_alt,
)
from fresqcos.channels.atmosphere import Atmosphere
from fresqcos.channels.probability_distributions import hoyt_pdf
from fresqcos.channels.collection_efficiency import (
    compute_collection_efficiency_pdf_annular_weak_turbulence,
    compute_collection_efficiency_pdf_circular_weak_turbulence,
)
import fresqcos.channels.fiber_coupling as smf
import pandas as pd
from scipy.integrate import quad
import numpy as np
from numbers import Real

# Zernike indices look-up table
max_n_wfs = 150  # Maximum radial index n returned by WFS
array_of_zernike_index = smf.get_zernikes_index_range(max_n_wfs)
lut_zernike_index_pd = pd.DataFrame(array_of_zernike_index[1:], columns=["n", "m", "j"])
lut_zernike_index_pd["j_Noll"] = smf.calculate_j_noll(
    lut_zernike_index_pd["n"], lut_zernike_index_pd["m"]
)


class LinkType(str, Enum):
    """Geometry of the free-space optical link."""

    HORIZONTAL = "horizontal"
    UPLINK = "uplink"
    DOWNLINK = "downlink"


class WaveType(str, Enum):
    """Wavefront model used for the Rytov approximation."""

    PLANE = "plane"
    SPHERICAL = "spherical"
    GAUSSIAN = "gaussian"


def input_plane_parameters(
    length: float,
    wavelength: float,
    waist_radius_in: float,
    radius_of_curvature_in: float,
) -> tuple[float, float]:
    """Calculate the input plane parameters for a beam.

    Parameters
    ----------
    length : float
        The propagation distance of the beam in meters.
    wavelength : float
        The wavelength of the beam in meters.
    waist_radius_in : float, optional
        The radius of the input beam waist in meters.
        Use np.inf for a plane wave, 0 for a spherical (point-source) wave.
        Defaults to np.inf (plane wave).
    radius_of_curvature_in : float, optional
        The radius of curvature of the input beam in meters.
        Use np.inf for a plane wave, 0 for a spherical (point-source) wave.
        Defaults to np.inf (plane wave).

    Returns
    -------
    tuple[float, float]
        A tuple containing the input beam parameters Theta_0 and Lambda_0.
    """
    if length == 0:
        return 1, 0

    # Plane wave: infinite waist, infinite radius of curvature
    if np.isinf(waist_radius_in) and np.isinf(radius_of_curvature_in):
        return 1, 0

    # Spherical wave: infinite waist, radius of curvature equal to propagation distance
    if waist_radius_in == np.inf and radius_of_curvature_in == length:
        return 0, 0

    # General Gaussian beam
    k = 2 * np.pi / wavelength
    lambda_in = 2 * length / (k * waist_radius_in**2)
    theta_in = 1 - length / radius_of_curvature_in
    return theta_in, lambda_in


def output_plane_parameters(
    length: float,
    wavelength: float,
    waist_radius_in: float,
    radius_of_curvature_in: float,
) -> tuple[float, float]:
    """Calculate the output plane parameters for a beam.

    Parameters
    ----------
    length : float
        The propagation distance of the beam in meters.
    wavelength : float
        The wavelength of the beam in meters.
    waist_radius_in : float, optional
        The radius of the input beam waist in meters.
        Use np.inf for a plane wave, 0 for a spherical (point-source) wave.
        Defaults to np.inf (plane wave).
    radius_of_curvature_in : float, optional
        The radius of curvature of the input beam in meters.
        Use np.inf for a plane wave, 0 for a spherical (point-source) wave.
        Defaults to np.inf (plane wave).

    Returns
    -------
    tuple[float, float]
        A tuple containing the output beam parameters Theta and Lambda.
    """
    if length == 0:
        return 1, 0

    # Plane wave: infinite waist, infinite radius of curvature
    if np.isinf(waist_radius_in) and np.isinf(radius_of_curvature_in):
        return 1, 0

    # Spherical wave: infinite waist, radius of curvature equal to propagation distance
    if waist_radius_in == np.inf and radius_of_curvature_in == length:
        return 0, 0

    # General Gaussian beam
    theta_in, lambda_in = input_plane_parameters(
        length, wavelength, waist_radius_in, radius_of_curvature_in
    )
    denom = theta_in**2 + lambda_in**2
    theta_out = theta_in / denom
    lambda_out = lambda_in / denom
    return theta_out, lambda_out


def compute_slant_integral_1(
    cn2_profile: callable,
    h_1: float,
    h_2: float,
    theta_out: float,
    normalized_dist: callable,
) -> float:
    """Compute the slant integral denoted as mu_1 in [Andrews/Phillips, 2005, Eqs 12.18 and 12.25].

    Parameters
    ----------
    cn2_profile : callable
        The refractive index structure constant profile as a function of altitude.
    normalized_dist : callable
        The normalized distance variable as a function of altitude.
    theta_out : float
        The output beam parameter Theta.
    h_1 : float
        The lower altitude in meters.
    h_2 : float
        The upper altitude in meters.

    Returns
    -------
    float
        The value of the slant integral.
    """
    theta_bar_out = 1 - theta_out
    scale = 1e14  # Scale factor to avoid numerical issues in integration
    integrand = (
        lambda h: cn2_profile(h)
        * (theta_out + theta_bar_out * (1 - normalized_dist(h))) ** (5 / 3)
        * scale
    )
    integral = quad(integrand, h_1, h_2)[0] / scale
    return integral


def compute_slant_integral_2(
    cn2_profile: callable, h_1: float, h_2: float, normalized_dist: callable
) -> float:
    """Compute the slant integral denoted as mu_2 in [Andrews/Phillips, 2005, Eqs 12.19 and 12.26].

    Parameters
    ----------
    cn2_profile : callable
        The refractive index structure constant profile as a function of altitude.
    h_1 : float
        The lower altitude in meters.
    h_2 : float
        The upper altitude in meters.
    normalized_dist : callable
        The normalized distance variable as a function of altitude.

    Returns
    -------
    float
        The value of the slant integral.
    """
    scale = 1e14  # Scale factor to avoid numerical issues in integration
    integrand = lambda h: cn2_profile(h) * normalized_dist(h) ** (5 / 3) * scale
    integral = quad(integrand, h_1, h_2)[0] / scale
    return integral


def compute_slant_integral_3(
    cn2_profile: callable,
    h_1: float,
    h_2: float,
    normalized_dist: callable,
    theta_out: float,
    lambda_out: float,
) -> float:
    """Compute the slant integral denoted as mu_3 in [Andrews/Phillips, 2005, Eq 12.37].

    Parameters
    ----------
    cn2_profile : callable
        The refractive index structure constant profile as a function of altitude.
    h_1 : float
        The lower altitude in meters.
    h_2 : float
        The upper altitude in meters.
    normalized_dist : callable
        The normalized distance variable as a function of altitude.
    theta_out : float
        The output beam parameter.
    lambda_out : float
        The output beam parameter.
    radius_of_curvature_in : float
        The radius of curvature of the input beam in meters.

    Returns
    -------
    float
        The value of the slant integral.
    """
    theta_bar_out = 1 - theta_out
    scale = 1e14  # Scale factor to avoid numerical issues in integration
    integrand = lambda h: np.real(
        cn2_profile(h)
        * (
            normalized_dist(h) ** (5 / 6)
            * (
                lambda_out * normalized_dist(h)
                + 1j * (1 - theta_bar_out * normalized_dist(h))
            )
            ** (5 / 6)
            - lambda_out ** (5 / 6) * normalized_dist(h) ** (5 / 3)
        )
        * scale
    )
    integral = quad(integrand, h_1, h_2)[0] / scale
    return integral


class Channel(ABC):
    """Abstract base class for any communication channel."""

    @abstractmethod
    def compute_channel_losses(self) -> float:
        """Return the total losses of the channel in dB."""
        pass


class FiberChannel(Channel):
    """A fiber optic communication channel."""

    def __init__(self, distance_km: float, loss_per_km: float):
        """Initialize the fiber channel with the given parameters.

        Parameters
        ----------
        distance_km : float
            Length of the fiber in kilometers.
        loss_per_km : float
            Attenuation coefficient in dB/km.
        """
        self.distance_km = distance_km
        self.loss_per_km = loss_per_km

    @property
    def distance_km(self) -> float:
        """Return the length of the fiber channel in km. Must be positive."""
        return self._distance_km

    @distance_km.setter
    def distance_km(self, value: float) -> None:
        if value <= 0:
            raise ValueError(f"distance_km must be positive, got {value}")
        self._distance_km = value

    @property
    def loss_per_km(self) -> float:
        """Return the attenuation coefficient of the fiber channel in dB/km. Must be positive."""
        return self._loss_per_km

    @loss_per_km.setter
    def loss_per_km(self, value: float) -> None:
        if value <= 0:
            raise ValueError(f"loss_per_km must be positive, got {value}")
        self._loss_per_km = value

    def compute_channel_losses(self) -> float:
        """Return the total losses of the fiber channel in dB."""
        return self.distance_km * self.loss_per_km


class FreeSpaceChannel(Channel, ABC):
    """Abstract base class for free-space optical communication channels."""

    def __init__(
        self,
        transmitter_station: TransmitterStation,
        receiver_station: ReceiverStation,
        atmospheric_channel: Atmosphere,
    ) -> None:
        """Initialize the free-space channel with the given parameters.

        Parameters
        ----------
        transmitter_station : TransmitterStation
            The station hosting the transmitter.
        receiver_station : ReceiverStation
            The station hosting the receiver.
        atmospheric_channel : Atmosphere
            The atmospheric effects on the channel.
        """
        self.transmitter_station = transmitter_station
        self.receiver_station = receiver_station
        self.atmospheric_channel = atmospheric_channel

    @property
    def transmitter_station(self) -> TransmitterStation:
        """Return the transmitter station. Must be an instance of TransmitterStation."""
        return self._transmitter_station

    @transmitter_station.setter
    def transmitter_station(self, value: TransmitterStation) -> None:
        if not isinstance(value, TransmitterStation):
            raise TypeError(
                f"transmitter_station must be an instance of TransmitterStation, got {type(value)}"
            )
        self._transmitter_station = value

    @property
    def receiver_station(self) -> ReceiverStation:
        """Return the receiver station. Must be an instance of ReceiverStation."""
        return self._receiver_station

    @receiver_station.setter
    def receiver_station(self, value: ReceiverStation) -> None:
        if not isinstance(value, ReceiverStation):
            raise TypeError(
                f"receiver_station must be an instance of ReceiverStation, got {type(value)}"
            )
        self._receiver_station = value

    @property
    def atmospheric_channel(self) -> Atmosphere:
        """Return the atmospheric channel. Must be an instance of Atmosphere."""
        return self._atmospheric_channel

    @atmospheric_channel.setter
    def atmospheric_channel(self, value: Atmosphere) -> None:
        if not isinstance(value, Atmosphere):
            raise TypeError(
                f"atmospheric_channel must be an instance of Atmosphere, got {type(value)}"
            )
        self._atmospheric_channel = value

    @property
    @abstractmethod
    def channel_length_m(self) -> float:
        """Return the length of the free-space channel in meters."""
        pass

    @property
    def pointing_error_var_x(self) -> float:
        """Return the pointing error variance in the x-direction in square meters."""
        pointing_error_x = self.transmitter_station.transmitter.pointing_error_x
        var_x = (pointing_error_x * self.channel_length_m) ** 2
        return var_x

    @property
    def pointing_error_var_y(self) -> float:
        """Return the pointing error variance in the y-direction in square meters."""
        pointing_error_y = self.transmitter_station.transmitter.pointing_error_y
        var_y = (pointing_error_y * self.channel_length_m) ** 2
        return var_y

    @abstractmethod
    def compute_rytov_variance(self, wave_type: WaveType) -> float:
        """Compute the Rytov variance of the link.

        Parameters
        ----------
        wave_type : WaveType
            Wavefront model: PLANE, SPHERICAL, or GAUSSIAN.

        Returns
        -------
        float
            The Rytov variance.
        """
        pass

    @abstractmethod
    def compute_coherence_width(self, wave_type: WaveType) -> float:
        """Compute the coherence width of the propagated beam.

        Parameters
        ----------
        wave_type : WaveType
            Wavefront model: PLANE, SPHERICAL, or GAUSSIAN.

        Returns
        -------
        float
            The coherence width in meters.
        """
        pass

    @abstractmethod
    def compute_turb_wandering_variance(self) -> float:
        """Compute the turbulence-induced beam wandering variance of a
        Gaussian beam in a free-space channel.

        Returns
        -------
        float
            The beam wandering variance in square meters.
        """
        pass

    def compute_total_wandering_var_x(self) -> float:
        """Compute the total beam wandering variance in the x-direction,
        including both turbulence-induced and pointing error contributions.

        Returns
        -------
        float
            The total beam wandering variance in square meters.
        """
        total_var_x = (
            self.compute_turb_wandering_variance() / 2 + self.pointing_error_var_x
        )
        return total_var_x

    def compute_total_wandering_var_y(self) -> float:
        """Compute the total beam wandering variance in the y-direction,
        including both turbulence-induced and pointing error contributions.

        Returns
        -------
        float
            The total beam wandering variance in square meters.
        """
        total_var_y = (
            self.compute_turb_wandering_variance() / 2 + self.pointing_error_var_y
        )
        return total_var_y

    def _wave_parameters_in(
        self, wave_type: WaveType, length: float
    ) -> tuple[float, float]:
        """Return wave parameters for the given wave_type.

        Parameters
        ----------
        wave_type : WaveType
            Wavefront model: PLANE, SPHERICAL, or GAUSSIAN.
        length : float
            The length of the link in meters.
        Returns
        -------
        tuple[float, float]
            The radius of curvature and waist radius for the input wave type.
        """
        if wave_type == WaveType.PLANE:
            return np.inf, np.inf
        elif wave_type == WaveType.SPHERICAL:
            return length, np.inf
        elif wave_type == WaveType.GAUSSIAN:
            return np.inf, self.transmitter_station.transmitter.waist_radius
        else:
            raise ValueError(f"Invalid wave_type: {wave_type}")

    def compute_beam_waist_radius_out_vac(self) -> float:
        """Compute the beam waist radius at the receiver (output) plane for propagation in vacuum.
        From [Andrews/Phillips, 2005, Eq 4.37].

        Returns
        -------
        float
            The vacuum beam waist radius at the receiver plane in meters.
        """
        wave_type = (
            WaveType.GAUSSIAN
        )  # Beam waist radius is only defined for Gaussian beams

        length = self.channel_length_m

        radius_of_curvature_in, waist_radius_in = self._wave_parameters_in(
            wave_type, length
        )
        theta_in, lambda_in = input_plane_parameters(
            length,
            self.transmitter_station.transmitter.wavelength,
            waist_radius_in,
            radius_of_curvature_in,
        )

        waist_radius_out = waist_radius_in * np.sqrt(theta_in**2 + lambda_in**2)
        return waist_radius_out

    def compute_long_term_beam_waist_radius_out_turb(self) -> float:
        """Compute the long-term beam waist radius at the receiver (output) plane
        for propagation in turbulence. From [Andrews/Phillips, 2005, Eq 7.45].

        Returns
        -------
        float
            The turbulence-induced long-term beam waist radius at the receiver plane in meters.
        """
        wave_type = (
            WaveType.GAUSSIAN  # Long-term beam waist radius is only defined for Gaussian beams
        )
        length = self.channel_length_m

        radius_of_curvature_in, waist_radius_in = self._wave_parameters_in(
            wave_type, length
        )
        _, lambda_out = output_plane_parameters(
            length,
            self.transmitter_station.transmitter.wavelength,
            waist_radius_in,
            radius_of_curvature_in,
        )
        waist_radius_vac = self.compute_beam_waist_radius_out_vac()
        waist_radius_out = waist_radius_vac * np.sqrt(
            1 + 1.63 * self.compute_rytov_variance(wave_type) ** (6 / 5) * lambda_out
        )

        return waist_radius_out

    def compute_short_term_beam_waist_radius_out(self) -> float:
        """Compute the short-term beam waist radius at the receiver (output) plane
        for propagation in turbulence. From [Andrews/Phillips, 2005, Eq 7.44].

        Returns
        -------
        float
            The short-term beam waist radius at the receiver plane in meters.
        """
        long_term_radius = self.compute_long_term_beam_waist_radius_out_turb()
        wandering_variance_turb = self.compute_turb_wandering_variance()
        short_term_radius = np.sqrt(long_term_radius**2 - wandering_variance_turb)

        return short_term_radius

    @abstractmethod
    def compute_channel_losses(self) -> float:
        """Compute the total losses of the free-space channel in dB."""
        pass

    @abstractmethod
    def draw_channel_pdf_sample(self) -> float:
        """Draw a random sample from the channel loss distribution."""
        pass


class SlantChannel(FreeSpaceChannel, ABC):
    """Abstract base class for slant free-space optical communication channels."""

    def __init__(
        self,
        transmitter_station: TransmitterStation,
        receiver_station: ReceiverStation,
        atmospheric_channel: Atmosphere,
        zenith_angle_deg: float | None = None,
    ) -> None:
        """Initialize the slant free-space channel with the given parameters.

        Parameters
        ----------
        transmitter_station : TransmitterStation
            The station hosting the transmitter.
        receiver_station : ReceiverStation
            The station hosting the receiver.
        atmospheric_channel : Atmosphere
            The atmospheric effects on the channel.
        zenith_angle_deg : float, optional
            The zenith angle of the link in degrees. If not provided,
            it will be computed from the station coordinates.
        """
        super().__init__(transmitter_station, receiver_station, atmospheric_channel)
        self.zenith_angle_deg = zenith_angle_deg
        if isinstance(atmospheric_channel.cn2_profile, Real):
            raise ValueError(
                "For slant channels, cn2_profile must be a callable function, "
                "not a single number."
            )

    @property
    def link_type(self) -> LinkType:
        """Return the link type based on the altitudes of the transmitter and receiver stations."""
        if self.transmitter_altitude_m == self.receiver_altitude_m:
            raise ValueError(
                "slant channels require different altitudes; use "
                "HorizontalChannel for equal altitude"
            )
        elif self.transmitter_altitude_m > self.receiver_altitude_m:
            return LinkType.DOWNLINK
        else:
            return LinkType.UPLINK

    def _lower_and_upper_stations(self) -> tuple[Station, Station]:
        """Return the lower and upper stations based on their altitudes."""
        if self.link_type == LinkType.DOWNLINK:
            return self.receiver_station, self.transmitter_station
        else:
            return self.transmitter_station, self.receiver_station

    @property
    def lower_altitude_m(self) -> float:
        """Return the altitude of the lower station in meters."""
        lower_station, _ = self._lower_and_upper_stations()
        return lower_station.altitude_m

    @property
    def higher_altitude_m(self) -> float:
        """Return the altitude of the higher station in meters."""
        _, upper_station = self._lower_and_upper_stations()
        return upper_station.altitude_m

    @property
    def zenith_angle_deg(self) -> float:
        """Return the zenith angle of the link in degrees.
        If not provided, it is computed from the station coordinates.
        """
        if self._zenith_angle_deg is not None:
            return self._zenith_angle_deg
        observer_station, target_station = self._lower_and_upper_stations()
        return zenith_angle_from_coordinates(
            observer_station.latitude_deg,
            observer_station.longitude_deg,
            observer_station.altitude_km,
            target_station.latitude_deg,
            target_station.longitude_deg,
            target_station.altitude_km,
        )

    @zenith_angle_deg.setter
    def zenith_angle_deg(self, value: float | None) -> None:
        if value is not None and not (0 <= value < 90):
            raise ValueError(f"zenith_angle must be in [0, 90) degrees, got {value}")
        self._zenith_angle_deg = value

    @property
    def zenith_angle_rad(self) -> float:
        """Return the zenith angle in radians."""
        return np.deg2rad(self.zenith_angle_deg)

    @property
    def transmitter_altitude_m(self) -> float:
        """Return the altitude of the transmitter station in meters."""
        return self.transmitter_station.altitude_m

    @property
    def receiver_altitude_m(self) -> float:
        """Return the altitude of the receiver station in meters."""
        return self.receiver_station.altitude_m

    @property
    def channel_length_m(self) -> float:
        """Return the length of the free-space channel in meters."""
        if self.zenith_angle_deg is not None:
            observer_station, target_station = self._lower_and_upper_stations()
            length_km = slant_range_from_zenith_angle(
                observer_station.altitude_km,
                target_station.altitude_km,
                self.zenith_angle_deg,
            )
        else:
            length_km = slant_range_from_coordinates(
                self.transmitter_station.latitude_deg,
                self.transmitter_station.longitude_deg,
                self.transmitter_station.altitude_km,
                self.receiver_station.latitude_deg,
                self.receiver_station.longitude_deg,
                self.receiver_station.altitude_km,
            )
        return length_km * 1e3

    def _normalized_distance_variable(self) -> callable:
        """Calculate the normalized distance variable xi for a given altitude h and link type.

        Returns
        -------
        callable
            The normalized distance variable xi as a function of altitude.
        """
        h_lower = self.lower_altitude_m
        h_upper = self.higher_altitude_m
        if self.link_type == LinkType.DOWNLINK:
            xi = lambda h: (h - h_lower) / (h_upper - h_lower)
        else:
            xi = lambda h: 1 - (h - h_lower) / (h_upper - h_lower)
        return xi

    @abstractmethod
    def compute_channel_losses(self) -> float:
        """Compute the total losses of the free-space channel in dB."""
        pass

    @abstractmethod
    def draw_channel_pdf_sample(self) -> float:
        """Draw a random sample from the channel loss distribution."""
        pass

    def compute_rytov_variance(self, wave_type: WaveType) -> float:
        """Compute the Rytov variance of the link [Andrews/Phillips, 2005, Eqs 12.92, 5.15 and 9.93].

        Parameters
        ----------
        wave_type : WaveType
            Wavefront model: PLANE, SPHERICAL, or GAUSSIAN.

        Returns
        -------
        float
            The Rytov variance.
        """
        k = 2 * np.pi / self.transmitter_station.transmitter.wavelength
        length = self.channel_length_m

        radius_of_curvature_in, waist_radius_in = self._wave_parameters_in(
            wave_type, length
        )
        theta_out, lambda_out = output_plane_parameters(
            length,
            self.transmitter_station.transmitter.wavelength,
            waist_radius_in,
            radius_of_curvature_in,
        )

        lower_alt = self.lower_altitude_m
        higher_alt = self.higher_altitude_m
        xi = self._normalized_distance_variable()

        integral = compute_slant_integral_3(
            self.atmospheric_channel.cn2_profile,
            lower_alt,
            higher_alt,
            xi,
            theta_out,
            lambda_out,
        )
        rytov_var = (
            8.7
            * integral
            * k ** (7 / 6)
            * (higher_alt - lower_alt) ** (5 / 6)
            * compute_sec(self.zenith_angle_deg) ** (11 / 6)
        )

        return rytov_var

    def compute_coherence_width(self, wave_type: WaveType) -> float:
        """Compute the coherence width of the propagated beam [Andrews/Phillips, 2005, derived from Eq 12.27, Eq 6.132].

        Parameters
        ----------
        wave_type : WaveType
            Wavefront model: PLANE, SPHERICAL, or GAUSSIAN.

        Returns
        -------
        float
            The coherence width in meters.
        """
        k = 2 * np.pi / self.transmitter_station.transmitter.wavelength
        length = self.channel_length_m

        radius_of_curvature_in, waist_radius_in = self._wave_parameters_in(
            wave_type, length
        )
        theta_out, lambda_out = output_plane_parameters(
            length,
            self.transmitter_station.transmitter.wavelength,
            waist_radius_in,
            radius_of_curvature_in,
        )

        xi = self._normalized_distance_variable()

        lower_alt = self.lower_altitude_m
        upper_alt = self.higher_altitude_m

        mu_1 = compute_slant_integral_1(
            self.atmospheric_channel.cn2_profile,
            lower_alt,
            upper_alt,
            theta_out,
            xi,
        )
        mu_2 = compute_slant_integral_2(
            self.atmospheric_channel.cn2_profile,
            lower_alt,
            upper_alt,
            xi,
        )
        coherence_width = (
            np.cos(self.zenith_angle_rad)
            / (0.423 * k**2 * (mu_1 + 0.622 * mu_2 * lambda_out ** (11 / 6)))
        ) ** (3 / 5)

        return coherence_width

    def compute_turb_wandering_variance(self) -> float:
        """Compute the turbulence-induced beam wandering variance
        of a Gaussian beam in a slant free-space channel.

        Returns
        -------
        float
            The beam wandering variance in square meters.
        """
        length = self.channel_length_m
        wave_type = (
            WaveType.GAUSSIAN
        )  # Wandering variance is only defined for Gaussian beams
        radius_of_curvature_in, waist_radius_in = self._wave_parameters_in(
            wave_type, length
        )
        theta_in, lambda_in = input_plane_parameters(
            length,
            self.transmitter_station.transmitter.wavelength,
            waist_radius_in,
            radius_of_curvature_in,
        )
        theta_bar_in = 1 - theta_in
        rytov_var = self.compute_rytov_variance(wave_type)
        tx_waist = self.transmitter_station.transmitter.waist_radius

        lower_alt = self.lower_altitude_m
        upper_alt = self.higher_altitude_m

        xi = self._normalized_distance_variable()

        scale = 1e14  # Scale factor to avoid numerical issues in integration
        integrand = (
            lambda h: self.atmospheric_channel.cn2_profile(h)
            * xi(h) ** 2
            / (
                (theta_in + theta_bar_in * xi(h)) ** 2
                + 1.63 * rytov_var ** (6 / 5) * lambda_in * (1 - xi(h)) ** (16 / 5)
            )
            ** (1 / 6)
            * scale
        )
        integral = quad(integrand, lower_alt, upper_alt)[0]
        wandering_variance = (
            7.25
            * (upper_alt - lower_alt) ** 2
            * compute_sec(self.zenith_angle_deg) ** 3
            * tx_waist ** (-1 / 3)
            * integral
            / scale
        )

        return wandering_variance


class HorizontalChannel(FreeSpaceChannel, ABC):
    """A horizontal free-space optical communication channel."""

    def __init__(
        self,
        transmitter_station: TransmitterStation,
        receiver_station: ReceiverStation,
        atmospheric_channel: Atmosphere,
        length_km: float | None = None,
    ) -> None:
        """Initialize the slant free-space channel with the given parameters.

        Parameters
        ----------
        transmitter_station : TransmitterStation
            The station hosting the transmitter.
        receiver_station : ReceiverStation
            The station hosting the receiver.
        atmospheric_channel : Atmosphere
            The atmospheric effects on the channel.
        length_km : float, optional
            The length of the channel in kilometers. If not provided,
            it will be computed from the station coordinates.
        """
        super().__init__(transmitter_station, receiver_station, atmospheric_channel)
        self.length_km = length_km
        if transmitter_station.altitude_km != receiver_station.altitude_km:
            raise ValueError(
                "HorizontalChannel requires the transmitter to be at the same altitude as the receiver"
            )

    @property
    def length_km(self) -> float:
        """Return the length of the horizontal channel in kilometers."""
        if self._length_km is not None:
            return self._length_km
        return slant_range_from_coordinates(
            self.transmitter_station.latitude_deg,
            self.transmitter_station.longitude_deg,
            self.transmitter_station.altitude_km,
            self.receiver_station.latitude_deg,
            self.receiver_station.longitude_deg,
            self.receiver_station.altitude_km,
        )

    @length_km.setter
    def length_km(self, value: float | None) -> None:
        if value is not None and value <= 0:
            raise ValueError(f"length_km must be positive, got {value}")
        self._length_km = value

    @property
    def cn2(self) -> float:
        """Return the Cn2 value used for the horizontal channel."""
        profile = self.atmospheric_channel.cn2_profile

        if callable(profile):
            h_min = compute_minimum_alt(
                self.length_km,
                self.transmitter_station.altitude_km,
            )
            return float(profile(h_min))

        return float(profile)

    @property
    def channel_length_m(self) -> float:
        """Return the length of the horizontal channel in meters."""
        return self.length_km * 1e3

    @abstractmethod
    def compute_channel_losses(self) -> float:
        pass

    def compute_rytov_variance(self, wave_type: WaveType) -> float:
        """Compute the Rytov variance of the link [Andrews/Phillips, 2005, Eqs 12.92, 5.15 and 9.93].

        Parameters
        ----------
        wave_type : WaveType
            Wavefront model: PLANE, SPHERICAL, or GAUSSIAN.

        Returns
        -------
        float
            The Rytov variance.
        """
        k = 2 * np.pi / self.transmitter_station.transmitter.wavelength
        length = self.channel_length_m

        radius_of_curvature_in, waist_radius_in = self._wave_parameters_in(
            wave_type, length
        )
        theta_out, lambda_out = output_plane_parameters(
            length,
            self.transmitter_station.transmitter.wavelength,
            waist_radius_in,
            radius_of_curvature_in,
        )

        rytov_var_plane = 1.23 * self.cn2 * k ** (7 / 6) * length ** (11 / 6)
        rytov_var = (
            3.86
            * rytov_var_plane
            * (
                0.4
                * ((1 + 2 * theta_out) ** 2 + 4 * lambda_out**2) ** (5 / 12)
                * np.cos(5 / 6 * np.arctan2((1 + 2 * theta_out), (2 * lambda_out)))
                - 11 / 16 * lambda_out ** (5 / 6)
            )
        )

        return rytov_var

    def compute_coherence_width(self, wave_type: WaveType) -> float:
        """Compute the coherence width of the propagated beam [Andrews/Phillips, 2005, derived from Eq 12.27, Eq 6.132].

        Parameters
        ----------
        wave_type : WaveType
            Wavefront model: PLANE, SPHERICAL, or GAUSSIAN.

        Returns
        -------
        float
            The coherence width in meters.
        """
        k = 2 * np.pi / self.transmitter_station.transmitter.wavelength
        length = self.channel_length_m

        radius_of_curvature_in, waist_radius_in = self._wave_parameters_in(
            wave_type, length
        )
        theta_out, lambda_out = output_plane_parameters(
            length,
            self.transmitter_station.transmitter.wavelength,
            waist_radius_in,
            radius_of_curvature_in,
        )

        if length == 0:
            coherence_width = np.inf
        else:
            coherence_width_plane = (0.423 * k**2 * self.cn2 * length) ** (-3 / 5)
            if theta_out == 1:
                alpha = 8 / 3
            elif theta_out >= 0:
                alpha = (1 - theta_out ** (8 / 3)) / (1 - theta_out)
            else:
                alpha = (1 + abs(theta_out) ** (8 / 3)) / (1 - theta_out)
            coherence_width = (8 / (3 * (alpha + 0.618 * lambda_out ** (11 / 6)))) ** (
                3 / 5
            ) * coherence_width_plane
        return coherence_width

    def compute_turb_wandering_variance(self) -> float:
        """Compute the turbulence-induced beam wandering variance
        for a Gaussian beam in a horizontal free-space channel.

        Returns
        -------
        float
            The beam wandering variance in square meters.
        """
        length = self.channel_length_m
        wave_type = (
            WaveType.GAUSSIAN
        )  # Wandering variance is only defined for Gaussian beams

        radius_of_curvature_in, waist_radius_in = self._wave_parameters_in(
            wave_type, length
        )
        theta_in, lambda_in = input_plane_parameters(
            length,
            self.transmitter_station.transmitter.wavelength,
            waist_radius_in,
            radius_of_curvature_in,
        )
        theta_bar_in = 1 - theta_in
        rytov_var = self.compute_rytov_variance(wave_type)
        tx_waist = self.transmitter_station.transmitter.waist_radius

        integrand = lambda xi: xi**2 / (
            (theta_in + theta_bar_in * xi) ** 2
            + 1.63 * rytov_var ** (6 / 5) * lambda_in * (1 - xi) ** (16 / 5)
        ) ** (1 / 6)
        integral = quad(integrand, 0, 1)[0]
        wandering_variance = (
            7.25 * self.cn2 * length**3 * tx_waist ** (-1 / 3) * integral
        )

        return wandering_variance


class DownlinkChannel(SlantChannel, ABC):
    """A downlink free-space optical communication channel."""

    def __init__(
        self,
        transmitter_station: TransmitterStation,
        receiver_station: ReceiverStation,
        atmospheric_channel: Atmosphere,
        zenith_angle_deg: float | None = None,
    ) -> None:
        """Initialize the downlink channel with the given parameters.

        Parameters
        ----------
        transmitter_station : TransmitterStation
            The station hosting the transmitter.
        receiver_station : ReceiverStation
            The station hosting the receiver.
        atmospheric_channel : Atmosphere
            The atmospheric effects on the channel.
        zenith_angle_deg : float, optional
            The zenith angle of the link in degrees. If not provided,
            it will be computed from the station coordinates.
        """
        super().__init__(
            transmitter_station, receiver_station, atmospheric_channel, zenith_angle_deg
        )
        if self.link_type is not LinkType.DOWNLINK:
            raise ValueError(
                "DownlinkChannel requires the transmitter to be above the receiver"
            )

    @abstractmethod
    def compute_channel_losses(self) -> float:
        pass

    @abstractmethod
    def draw_channel_pdf_sample(self) -> float:
        """Draw a random sample from the channel loss distribution."""
        pass


class UplinkChannel(SlantChannel, ABC):
    """An uplink free-space optical communication channel."""

    def __init__(
        self,
        transmitter_station: TransmitterStation,
        receiver_station: ReceiverStation,
        atmospheric_channel: Atmosphere,
        zenith_angle_deg: float | None = None,
    ) -> None:
        """Initialize the uplink channel with the given parameters.

        Parameters
        ----------
        transmitter_station : TransmitterStation
            The station hosting the transmitter.
        receiver_station : ReceiverStation
            The station hosting the receiver.
        atmospheric_channel : Atmosphere
            The atmospheric effects on the channel.
        zenith_angle_deg : float, optional
            The zenith angle of the link in degrees. If not provided,
            it will be computed from the station coordinates.
        """
        super().__init__(
            transmitter_station, receiver_station, atmospheric_channel, zenith_angle_deg
        )
        if self.link_type is not LinkType.UPLINK:
            raise ValueError(
                "UplinkChannel requires the transmitter to be below the receiver"
            )

    @abstractmethod
    def compute_channel_losses(self) -> float:
        pass


class SatToAerialChannel(DownlinkChannel):
    """A satellite to aerial platform free-space optical communication channel."""

    def __init__(
        self,
        transmitter_station: TransmitterStation,
        receiver_station: ReceiverStation,
        atmospheric_channel: Atmosphere,
        zenith_angle_deg: float | None = None,
    ) -> None:
        """Initialize the satellite to aerial platform channel with the given parameters.

        Parameters
        ----------
        transmitter_station : TransmitterStation
            The station hosting the transmitter.
        receiver_station : ReceiverStation
            The station hosting the receiver.
        atmospheric_channel : Atmosphere
            The atmospheric effects on the channel.
        zenith_angle_deg : float, optional
            The zenith angle of the link in degrees. If not provided,
            it will be computed from the station coordinates.
        """
        super().__init__(
            transmitter_station, receiver_station, atmospheric_channel, zenith_angle_deg
        )

    def compute_collection_efficiency_pdf(self, eta: np.ndarray) -> np.ndarray:
        """Compute the collection efficiency PDF for a satellite to
        aerial platform channel.

        Parameters
        ----------
        eta : np.ndarray
            The collection efficiency values at which to evaluate the PDF.

        Returns
        -------
        float
            The collection efficiency PDF.
        """
        rx_radius = self.receiver_station.receiver.aperture / 2
        var_x = self.compute_total_wandering_var_x()
        var_y = self.compute_total_wandering_var_y()
        std_x = np.sqrt(var_x)
        std_y = np.sqrt(var_y)

        q = min(std_x, std_y) / max(std_x, std_y)
        omega = var_x + var_y
        radial_pdf = lambda r: hoyt_pdf(r, q, omega)

        collection_efficiency_pdf = (
            compute_collection_efficiency_pdf_circular_weak_turbulence(
                eta,
                radial_pdf,
                rx_radius,
                self.compute_short_term_beam_waist_radius_out(),
            )
        )
        return collection_efficiency_pdf

    def compute_collection_efficiency_pdf_annular(self, eta: np.ndarray) -> np.ndarray:
        """Compute the collection efficiency PDF for a satellite to
        aerial platform channel with an annular receiver aperture.

        Parameters
        ----------
        eta : np.ndarray
            The collection efficiency values at which to evaluate the PDF.

        Returns
        -------
        float
            The collection efficiency PDF.
        """
        rx_radius = self.receiver_station.receiver.aperture / 2
        inner_radius = self.receiver_station.receiver.obscuration_ratio * rx_radius
        var_x = self.compute_total_wandering_var_x()
        var_y = self.compute_total_wandering_var_y()
        std_x = np.sqrt(var_x)
        std_y = np.sqrt(var_y)

        q = min(std_x, std_y) / max(std_x, std_y)
        omega = var_x + var_y
        radial_pdf = lambda r: hoyt_pdf(r, q, omega)

        collection_efficiency_pdf = (
            compute_collection_efficiency_pdf_annular_weak_turbulence(
                eta,
                radial_pdf,
                rx_radius,
                inner_radius,
                self.compute_short_term_beam_waist_radius_out(),
            )
        )
        return collection_efficiency_pdf

    def compute_coupling_efficiency_pdf(self, eta_smf: np.ndarray) -> np.ndarray:
        """Compute probability density function (PDF) of single mode fiber (SMF) coupling efficiency [Canuet et al., 2018].

        ## Parameters
        `eta_smf` : np.ndarray
            Input random variable values to calculate pdf for.
        ## Returns
        `smf_pdf` : np.ndarray
            SMF PDF for input eta.
        """
        z = self.channel_length_m
        rx_aperture = self.receiver_station.receiver.aperture
        wavelength = self.transmitter_station.transmitter.wavelength
        obs_ratio = self.receiver_station.receiver.obscuration_ratio
        n = np.array(lut_zernike_index_pd["n"].values)
        rytov_var = self.compute_rytov_variance(WaveType.GAUSSIAN)

        # Check of the condition for aperture averaging
        if rytov_var < 1:
            check = np.sqrt(wavelength * z)
        else:
            check = 0.36 * np.sqrt(wavelength * z) * (rytov_var ** (-3 / 5))
        if rx_aperture < check:
            print("Warning ! The aperture averaging hypothesis is not valid for \
                this set of parameters. Use bigger values of receiving aperture size.")

        r0 = self.compute_coherence_width(WaveType.GAUSSIAN)
        bj2 = smf.bn2_zernike(rx_aperture, r0, n)

        bj2_pointing_error_x = (
            self.pointing_error_var_x * (np.pi * rx_aperture / wavelength / 2) ** 2
        )
        bj2_pointing_error_y = (
            self.pointing_error_var_y * (np.pi * rx_aperture / wavelength / 2) ** 2
        )

        bj2[0] += bj2_pointing_error_x
        bj2[1] += bj2_pointing_error_y

        # Check if we are below the Rayleigh criterion
        bj_wvln = np.sqrt(bj2) / (2 * np.pi)
        bj_wlvn_max = np.max(bj_wvln)
        if bj_wlvn_max > 0.05:
            print(
                f" Warning ! The maximum Zernike coefficient std in wavelenghts is {bj_wlvn_max}. \
                The SMF PDF is accurate below the Rayleigh criterion (0.05). \
                You may need to use higher order of correction or smaller \
                integration time of the AO system."
            )

        beta_opt = smf.beta_opt(obs_ratio)
        eta_smf_max = smf.eta_smf_max(obs_ratio, beta_opt)
        print(f"Maximum SMF coupling efficiency is {eta_smf_max}.")
        smf_pdf = smf.compute_eta_smf_probability_distribution(
            eta_smf, eta_smf_max, bj2
        )
        return smf_pdf

    def draw_channel_pdf_sample(self) -> float:
        """Draw a random sample from the channel loss distribution."""
        pass

    def compute_channel_losses(self) -> float:
        pass


class AerialToSatChannel(UplinkChannel):
    """An aerial platform to satellite free-space optical communication channel."""

    def compute_channel_losses(self) -> float:
        pass


class AerialToGroundChannel(DownlinkChannel):
    """An aerial platform to ground free-space optical communication channel."""

    def compute_channel_losses(self) -> float:
        pass


class GroundToAerialChannel(UplinkChannel):
    """A ground to aerial platform free-space optical communication channel."""

    def compute_channel_losses(self) -> float:
        pass


class AerialToAerialChannel(HorizontalChannel):
    """An aerial platform to aerial platform free-space optical communication channel."""

    def __init__(
        self,
        transmitter_station: TransmitterStation,
        receiver_station: ReceiverStation,
        atmospheric_channel: Atmosphere,
        length_km: float | None = None,
    ) -> None:
        """Initialize the slant free-space channel with the given parameters.

        Parameters
        ----------
        transmitter_station : TransmitterStation
            The station hosting the transmitter.
        receiver_station : ReceiverStation
            The station hosting the receiver.
        atmospheric_channel : Atmosphere
            The atmospheric effects on the channel.
        length_km : float, optional
            The length of the channel in kilometers. If not provided,
            it will be computed from the station coordinates.
        """
        super().__init__(
            transmitter_station, receiver_station, atmospheric_channel, length_km
        )

    def compute_channel_losses(self) -> float:
        pass

    def draw_channel_pdf_sample(self) -> float:
        pass


class SatToSatChannel(HorizontalChannel):
    """A satellite to satellite free-space optical communication channel."""

    def compute_channel_losses(self) -> float:
        pass


class SatToGroundChannel(DownlinkChannel):
    """A satellite to ground free-space optical communication channel."""

    def __init__(
        self,
        transmitter_station: TransmitterStation,
        receiver_station: ReceiverStation,
        atmospheric_channel: Atmosphere,
        zenith_angle_deg: float | None = None,
    ) -> None:
        """Initialize the satellite to ground channel with the given parameters.

        Parameters
        ----------
        transmitter_station : TransmitterStation
            The station hosting the transmitter.
        receiver_station : ReceiverStation
            The station hosting the receiver.
        atmospheric_channel : Atmosphere
            The atmospheric effects on the channel.
        """
        super().__init__(
            transmitter_station, receiver_station, atmospheric_channel, zenith_angle_deg
        )

    def compute_channel_losses(self) -> float:
        pass

    def draw_channel_pdf_sample(self) -> float:
        pass


class GroundToSatChannel(UplinkChannel):
    """A ground to satellite free-space optical communication channel."""

    def __init__(
        self,
        transmitter_station: TransmitterStation,
        receiver_station: ReceiverStation,
        atmospheric_channel: Atmosphere,
        zenith_angle_deg: float | None = None,
    ) -> None:
        """Initialize the ground to satellite channel with the given parameters.

        Parameters
        ----------
        transmitter_station : TransmitterStation
            The station hosting the transmitter.
        receiver_station : ReceiverStation
            The station hosting the receiver.
        atmospheric_channel : Atmosphere
            The atmospheric effects on the channel.
        """
        super().__init__(
            transmitter_station, receiver_station, atmospheric_channel, zenith_angle_deg
        )

    def compute_channel_losses(self) -> float:
        pass

    def draw_channel_pdf_sample(self) -> float:
        pass
