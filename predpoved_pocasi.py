def get_weather_forecast(lokalita):
    import requests
    import json
    import pandas as pd
    from datetime import date, timedelta
    import config_proxy  # Proxy vstupy
    from dateutil import parser
    #Detmarovice    
    #API URL pro získání předpovědi počasí pro obě lokality


    if lokalita == "chomutov_1":
        url = "https://api.met.no/weatherapi/locationforecast/2.0/compact?lat=50.46651944396418&lon=13.398084640502931&altitude=362"  #chomutov_1

    user_agent = {'User-agent': 'heat-demand-predictor'}
    
    #proxy pro připojení api
    proxy = {
        "http":  getattr(config_proxy, "HTTP_PROXY",  None),
        "https": getattr(config_proxy, "HTTPS_PROXY", None),
    }

    response = requests.get(url, headers=user_agent, proxies=proxy)
    d = response.json()
    r = json.dumps(d)
    
    datum = date.today()
    den = datum.strftime('%d')
    datum_1 = date.today() + timedelta(days=1)
    den_1 = datum_1.strftime('%d')
    datum_2 = date.today() + timedelta(days=2)
    den_2 = datum_2.strftime('%d')
    #print("Dnes je: " + datum.strftime('%d-%m-%Y'))
    #print("Zitra je: " + datum_1.strftime('%d-%m-%Y'))
    #print("\n")
    data = datum.strftime('%Y%m%d')
    #soubor = r"C:\Users\micha\OneDrive\Plocha\vb\COMMON\meteo_orlova_test.txt"
    out_df = pd.DataFrame()
    for i in range(120):
        #print(d["properties"]["timeseries"][i]["time"])
        try:
            cas_text = d["properties"]["timeseries"][i]["time"]
            #print (cas_text)
            cas = parser.parse(cas_text)
            #print (cas.day)
            value = round(d["properties"]["timeseries"][i]["data"]["instant"]["details"]["air_temperature"], 2)
            #print (cas , value)
            out_df.loc[i, "Datum"] = cas
            out_df.loc[i, "venkovni_teplota"] = value
            data = data + ";" + str(value)
        except:
            pass
    #data = data + ";"        
    #print(data)
    out_df = out_df.set_index("Datum")
    out_df.index = out_df.index.tz_localize(None).astype('datetime64[ns]')
    
    
    return out_df
