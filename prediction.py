from collections.abc import Iterable
from datetime import timedelta
from pathlib import Path
from typing import Final, cast

import numpy as np
import pandas as pd
import xgboost as xgb

from location.abc_location import AbcLocation
from weather_forecast.abc_forecast import ABCForecast



class Prediction:
    """Heat demand prediction class."""

    time_shift_hours = 3

    def __init__(self, weather_forecast: ABCForecast):
        self.weather_forecast = weather_forecast

    def predict(
        self,
        locations: Iterable[AbcLocation],
        date_from: pd.Timestamp,
        date_to: pd.Timestamp,
    ) -> pd.DataFrame:
        """Create final df with predictions and outdoor temperatures for all locations."""
        final_data = None
        for location in locations:
            location_data = self._predict_location(location, date_from, date_to)

            if final_data is None:
                final_data = location_data.copy()
            else:
                final_data = final_data.merge(location_data, how="left", left_index=True, right_index=True)
                if final_data.isna().to_numpy().any():
                    num_cols = final_data.select_dtypes(include="number").columns
                    final_data[num_cols] = final_data[num_cols].interpolate(method="time", limit_direction="both")

        assert final_data is not None
        final_data.index.name = None

        return final_data

    def _predict_location(
        self,
        location: AbcLocation,
        date_from: pd.Timestamp,
        date_to: pd.Timestamp,
    ) -> pd.DataFrame:
        """
        Load model and weather forecast data, and make prediction.

        Returns:
            pd.DataFrame: Prediction data for a single location.
                Dataframe with time index for date_from to date_to and columns
                named according to the ID of the corresponding heat contract.
        """
        data_weather = self.weather_forecast.get_forecast(
            location, date_from,
            # we take weather data with an overlap to cover transport the delay
            date_to + timedelta(hours=self.time_shift_hours),
        )
        data_result = self._heat_prediction(data_weather, location)
        data_result = self._traffic_delay(data_result, location)

        assert isinstance(data_result, pd.DataFrame)
        assert isinstance(data_result.index, pd.DatetimeIndex)

        # the data has overlap on both sides due to transport delay,
        # we return only a slice for the requested period
        data_result = data_result[date_from:date_to]

        for augmenter in location.augmenters:
            data_result = augmenter.augment(location, data_result, data_weather)

        return self._finalize_location_data(data_result, location)
    
    def _finalize_location_data(self, data: pd.DataFrame, location: AbcLocation) -> pd.DataFrame:
        """This method can be overridden in child classes to adjust the final data."""
        return data[["predikce_dodavky_tepla", "venkovni_teplota"]]

    
    def _heat_prediction(self, data_weather: pd.DataFrame, location: AbcLocation) -> pd.DataFrame:
        """Predict heat demand for a non-virtual location using the trained model."""
        model = self._load_model(location)
        hyperparameters = self._hyperparameters(data_weather)
        x = hyperparameters[model.feature_names]

        dx = xgb.DMatrix(x, feature_names=model.feature_names)
        y_pred = model.predict(dx)
        data_result = x.copy()
        data_result["predikce_dodavky_tepla"] = y_pred

        data_result = data_result[["venkovni_teplota", "predikce_dodavky_tepla"]]
        data_result["venkovni_teplota"] = data_result["venkovni_teplota"].astype(float).round(1)

        return data_result

    def _traffic_delay(self, data: pd.DataFrame, location: AbcLocation) -> pd.DataFrame:
        """Adjust prediction data for transport delay in the EDE/EPRU/ETU network.
        final output is dataframe with interpolated timestamps for full hours."""
        traffic_delay_df = data.copy()
        
        # here is the calculated output temperature from heat source, it depends on outside temperature, and to calculted this temperature there is other 
        # parameters which are specific for each location
        traffic_delay_df[f"ekv_temp_{location}"] = location.ti + 0.5*(location.t1-location.t2)*(location.ti - traffic_delay_df["venkovni_teplota"])/(location.ti-(-15))+0.5*(location.t1 + location.t2-2*location.ti)*((location.ti-traffic_delay_df["venkovni_teplota"])/(location.ti-(-15)))**0.8
        hour = traffic_delay_df.index.hour
        mask = traffic_delay_df["venkovni_teplota"] >= 15
        traffic_delay_df.loc[mask, f"ekv_temp_{location}"] = np.where((hour >= 6) & (hour < 22), location.t_summer_1, location.t_summer_2)[mask]
        
        #doing 4h moving average for smoother curve, no big spikes
        s = traffic_delay_df["predikce_dodavky_tepla"]
        fwd_mean_4h = pd.concat([s, s.shift(-1), s.shift(-2), s.shift(-3)], axis=1).mean(axis=1)
        safe_mean_prediction = fwd_mean_4h.replace(0, np.nan)
        traffic_delay_df[f"4h_MA_heat_prediction_{location}"] = safe_mean_prediction
        
        traffic_delay_df[f"flow_{location}"] = ((traffic_delay_df[f"4h_MA_heat_prediction_{location}"] / 3.6 * 1000) / (4.187 * (traffic_delay_df[f"ekv_temp_{location}"] - location.t2))) / 980  #m3/s
        traffic_delay_df[f"flow_{location} m3/h"] = ((traffic_delay_df[f"4h_MA_heat_prediction_{location}"] / 3.6 * 1000) / (4.187 * (traffic_delay_df[f"ekv_temp_{location}"] - location.t2))) / 980 * 3600 #m3/h
        traffic_delay_df[f"traffic_delay_{location}"] = (location.length / ((traffic_delay_df[f"flow_{location}"] * 4) / (np.pi * location.dn**2))) / 3600  #hours
        traffic_delay_df = traffic_delay_df.reset_index()
        traffic_delay_df[f"time_at_power_plant {location}"] = traffic_delay_df["datum"] - pd.to_timedelta(traffic_delay_df[f"traffic_delay_{location}"], unit='h').dt.floor("s")
        
        time_stamp = traffic_delay_df.iloc[0][f"time_at_power_plant {location}"].floor("1h")
        future = pd.date_range(start=time_stamp, periods=int(len(traffic_delay_df)), freq='1h', name = "future_na_zdroji")
        future_df = pd.Series(future)
        
        df = pd.DataFrame({f"time_at_power_plant {location}": pd.concat([traffic_delay_df[f"time_at_power_plant {location}"], future_df], ignore_index=True)}).sort_values(f"time_at_power_plant {location}").reset_index(drop=True)
        timeline = df[f"time_at_power_plant {location}"]
        df_final = traffic_delay_df[[f"time_at_power_plant {location}", "venkovni_teplota", "predikce_dodavky_tepla"]].set_index(f"time_at_power_plant {location}").reindex(timeline)
        
        df_final = df_final.interpolate(method="time", limit_direction="both")
        
        assert isinstance(df_final, pd.DataFrame)
        assert isinstance(df_final.index, pd.DatetimeIndex)
        dt_index = cast(pd.DatetimeIndex, df_final.index)
        
        df_final.index.name = "datum"
        # Filtering final df with full hours only
        try:
            df_final = df_final[(dt_index.minute == 0) & (dt_index.second == 0) & (dt_index.microsecond == 0)]
        except Exception: # noqa: BLE001
            df_final = df_final[(dt_index.minute == 0) & (dt_index.second == 0)]

        return df_final


    def _hyperparameters(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Creating hyperparameters to match the model during training. Adjusting
        input information from forecasts, the output is a dataframe with new columns.
        """
        data = data.copy()
        data.index = pd.to_datetime(data.index)

        data["hodina"] = data.index.hour
        data["den_v_tydnu"] = data.index.dayofweek
        data["mesic"] = data.index.month
        data["vikend"] = (data.index.dayofweek >= 5).astype(int)
        data["vikend_x_hour"] = (data.index.dayofweek >= 5).astype(int) * data["hodina"]
        data["cos_mesic"] = np.cos(2 * np.pi * data.index.month / 12)
        data["sin_mesic"] = np.sin(2 * np.pi * data.index.month / 12)
        data["den_cos"] = np.cos(2 * np.pi * data.index.dayofweek / 7)
        data["den_sin"] = np.sin(2 * np.pi * data.index.dayofweek / 7)
        data["hour_sin"] = np.sin(2 * np.pi * data.index.hour / 24)
        data["hour_cos"] = np.cos(2 * np.pi * data.index.hour / 24)
        data["day_of_year_sin"] = np.sin(2 * np.pi * data.index.dayofyear / 365)
        data["day_of_year_cos"] = np.cos(2 * np.pi * data.index.dayofyear / 365)

        if "sezona" not in data.columns:
            mask_leto = pd.Series(data.index.strftime("%m-%d"), index=data.index)
            data["sezona"] = mask_leto.between("05-25", "09-28").astype(int)

        t_base = 15
        data["HDH"] = np.maximum(t_base - data["venkovni_teplota"], 0)

        return data

    def _load_model(self, location: AbcLocation) -> xgb.Booster:
        """Load the prediction model for the location."""
        package_dir = Path(__file__).parent
        model_path = str(package_dir / f"models/model_{location}.json")
        #print(f"loading: {model_path!r}")
        #print(f"ascii?: {model_path.isascii()}")
        model = xgb.Booster()
        model.load_model(model_path)
        return model
