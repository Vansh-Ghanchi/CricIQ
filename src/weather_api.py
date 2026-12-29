import requests

# Major IPL stadiums coordinates (lat, lon)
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
    "Punjab Cricket Association IS Bindra Stadium": (30.6909, 76.7375),
    "Maharaja Yadavindra Singh International Cricket Stadium": (30.7850, 76.7150),
    "Himachal Pradesh Cricket Association Stadium": (32.1976, 76.3259),
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium": (26.8114, 81.0169),
    "Brabourne Stadium": (18.9322, 72.8256),
    "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium": (17.7978, 83.3525),
}

def get_live_weather(venue_name: str):
    """Fetch live temp, humidity, dew point & rain % from free Open-Meteo API."""
    coords = None
    for key, val in STADIUM_COORDS.items():
        if key.lower() in venue_name.lower() or venue_name.lower() in key.lower():
            coords = val
            break

    if not coords:
        return None

    lat, lon = coords
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}"
        f"&current=temperature_2m,relative_humidity_2m,dew_point_2m,precipitation_probability"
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
            "dew_risk": dew_risk,
            "temp_dew_gap": round(gap, 1),
        }
    except Exception:
        return None