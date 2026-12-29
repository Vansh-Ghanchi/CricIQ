import requests

# Major IPL stadiums coordinates (lat, lon) keyed by canonical names (plus common aliases)
STADIUM_COORDS = {
    "M Chinnaswamy Stadium": (12.9788, 77.5996),
    "M.Chinnaswamy Stadium": (12.9788, 77.5996),
    "Wankhede Stadium": (18.9389, 72.8258),
    "Narendra Modi Stadium": (23.0917, 72.5975),
    "MA Chidambaram Stadium": (13.0628, 80.2793),
    "M. A. Chidambaram Stadium": (13.0628, 80.2793),
    "Eden Gardens": (22.5646, 88.3433),
    "Arun Jaitley Stadium": (28.6379, 77.2432),
    "Rajiv Gandhi International Stadium": (17.4065, 78.5505),
    "Sawai Mansingh Stadium": (26.8940, 75.8033),
    "IS Bindra Stadium, Mohali": (30.6909, 76.7375),
    "Punjab Cricket Association IS Bindra Stadium": (30.6909, 76.7375),
    "Maharaja Yadavindra Singh International Cricket Stadium": (30.7850, 76.7150),
    "Maharashtra Cricket Association Stadium": (18.6745, 73.7065),
    "Himachal Pradesh Cricket Association Stadium": (32.1976, 76.3259),
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium": (26.8114, 81.0169),
    "Brabourne Stadium": (18.9322, 72.8256),
    "Dr DY Patil Sports Academy": (19.0436, 73.0268),
    "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium": (17.7978, 83.3525),
    "Barsapara Cricket Stadium": (26.1404, 91.7371),
    "Holkar Cricket Stadium": (22.7244, 75.8794),
    "Saurashtra Cricket Association Stadium": (22.3627, 70.7107),
    "Shaheed Veer Narayan Singh International Stadium": (21.2036, 81.8231),
    "JSCA International Stadium Complex": (23.3106, 85.2747),
    "Sheikh Zayed Stadium": (24.3967, 54.5408),
    "Dubai International Cricket Stadium": (25.0467, 55.2191),
    "Sharjah Cricket Stadium": (25.3310, 55.4209),
}

_COMPASS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def _deg_to_compass(deg) -> str:
    if deg is None:
        return "N/A"
    return _COMPASS[int((deg + 22.5) // 45) % 8]


def get_live_weather(venue_name: str):
    """Fetch live temp, humidity, dew point, rain, wind, cloud, pressure & UV from Open-Meteo API."""
    if not isinstance(venue_name, str) or not venue_name.strip():
        return None

    target = venue_name.strip().lower()
    coords = None
    for key, val in STADIUM_COORDS.items():
        key_l = key.lower()
        if key_l in target or target in key_l:
            coords = val
            break

    if not coords:
        return None

    lat, lon = coords
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}"
        f"&current=temperature_2m,relative_humidity_2m,dew_point_2m,precipitation_probability,"
        f"precipitation,wind_speed_10m,wind_direction_10m,cloud_cover,surface_pressure,uv_index"
        f"&timezone=Asia/Kolkata"
    )
    try:
        r = requests.get(url, timeout=5)
        r.raise_for_status()
        cur = r.json().get("current", {})
        temp = cur.get("temperature_2m")
        humidity = cur.get("relative_humidity_2m")
        dew_point = cur.get("dew_point_2m")
        rain_prob = cur.get("precipitation_probability", 0)
        precipitation = cur.get("precipitation", 0.0)
        wind_speed = cur.get("wind_speed_10m")
        wind_dir_deg = cur.get("wind_direction_10m")
        cloud_cover = cur.get("cloud_cover")
        pressure = cur.get("surface_pressure")
        uv_index = cur.get("uv_index")

        gap = (temp - dew_point) if (temp is not None and dew_point is not None) else 10
        if gap <= 3:
            dew_risk = "High"
        elif gap <= 6:
            dew_risk = "Moderate"
        else:
            dew_risk = "Low"

        return {
            "temp": temp,
            "humidity": humidity,
            "dew_point": dew_point,
            "rain_prob": rain_prob,
            "precipitation": precipitation,
            "wind_speed": wind_speed,
            "wind_dir": _deg_to_compass(wind_dir_deg),
            "cloud_cover": cloud_cover,
            "pressure": pressure,
            "uv_index": uv_index,
            "dew_risk": dew_risk,
            "temp_dew_gap": round(gap, 1),
        }
    except Exception:
        return None
