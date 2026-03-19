import boto3
import pandas as pd
from boto3.dynamodb.conditions import Key

class DynamoDB_Retrieval_Tool:
    def __init__(self):
        self.dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
        self.table = self.dynamodb.Table('demand_hist')
        self.stat_table = self.dynamodb.Table('summary_stats')
        self.all_counties = ['Alameda', 'Alpine', 'Amador', 'Butte', 'Calaveras', 'Colusa', 'Contra Costa', 'Del Norte', 'El Dorado', 'Fresno', 'Glenn', 'Humboldt', 'Imperial', 'Inyo', 'Kern', 'Kings', 'Lake', 'Lassen', 'Los Angeles', 'Madera', 'Marin', 'Mariposa', 'Mendocino', 'Merced', 'Modoc', 'Mono', 'Monterey', 'Napa', 'Nevada', 'Orange', 'Placer', 'Plumas', 'Riverside', 'Sacramento', 'San Benito', 'San Bernardino', 'San Diego', 'San Francisco', 'San Joaquin', 'San Luis Obispo', 'San Mateo', 'Santa Barbara', 'Santa Clara', 'Santa Cruz', 'Shasta', 'Sierra', 'Siskiyou', 'Solano', 'Sonoma', 'Stanislaus', 'Sutter', 'Tehama', 'Trinity', 'Tulare', 'Tuolumne', 'Ventura', 'Yolo', 'Yuba']

        self.all_features = {
            'total_daily_electricity_usage', 'pred_total_daily_electricity_usage',
            'area','per_capita_personal_income_adjusted', 'total_pop',
            'hdd65_pop', 'cdd65_pop', 'tavg_k', 'tmin_k_pop', 'dpt_morning_k_pop',
            'dpt_afternoon_k_pop', 'dpt_afternoon_k_mean', 'spfh_peak_kgkg_pop',
            'cloud_cover_pct_pop', 'wind_low_ms_pop', 'wind_peak_ms_mean',
            'cuml_utility_cap', 'bev', 'est_median_income', 'date', 'month', 'hour_of_max'
        }

    def time_window_filter(self, features: list, start_date:str='2018-01-01', end_date:str='2024-12-31', counties:list | None = None) -> pd.DataFrame:
        """
        Filters on dates and county if present. Pass counties as list.
        """
        results = []
        features = [f.lower() for f in features]
        selected_counties = counties if counties else self.all_counties

        for county in selected_counties:
            filter_expr = Key('county').eq(county) & Key('date').between(start_date, end_date)

            kwargs = {
                'KeyConditionExpression': filter_expr,
                'ProjectionExpression': 'county, #d, ' + ', '.join(f'#{f}' for f in features),
                'ExpressionAttributeNames': {'#d': 'date', **{f'#{f}': f for f in features}}
            }
            while True:
                response = self.table.query(**kwargs)
                results.extend(response.get('Items', []))

                # If there are more pages, continue
                last_key = response.get('LastEvaluatedKey')
                if not last_key:
                    break
                kwargs['ExclusiveStartKey'] = last_key
        df = pd.DataFrame(results)

        if df.empty:
            # Return empty df with correct columns so downstream code doesn't break
            return pd.DataFrame(columns=['county', 'date'] + features)

        # Fill missing feature columns (sparse DynamoDB items won't have all attributes)
        for f in features:
            if f not in df.columns:
                df[f] = None  # or pd.NA
            else:
                df[f] = pd.to_numeric(df[f], errors='coerce')

        return df
            # filter = Key('county').eq(county) & Key('date').between(start_date, end_date)
            # response = self.table.query(KeyConditionExpression=filter,
            #                             ProjectionExpression='county, #d, ' + ', '.join(f'#{f}' for f in features),
            #                             ExpressionAttributeNames={'#d': 'date', **{f'#{f}': f for f in features}}
            #                             )
            # results.extend(response.get('Items',[]))

            #results = pd.DataFrame(results)

            #return results
    

    def extreme_event_subset(self, results:pd.DataFrame, input_features:list, percent:int=95,direction:str="high") -> pd.DataFrame:
        """
        Executes after time_window_filter for timeframe (and county if specified).
        Filters extreme events (>= 95th or 99th percentile); asks for peak, extreme, or worst-case values       
        """
        # get quartiles from summary stats table
        # pct_col = f"{percent}pct"

        # response = self.dynamodb.batch_get_item(
        #     RequestItems={
        #         self.stat_table.table_name: {
        #             'Keys': [{'feature': f} for f in input_features],
        #             'ProjectionExpression': 'feature, #p',
        #             'ExpressionAttributeNames': {'#p': pct_col}
        #         }
        #     }
        # )

        # stats = response['Responses'].get(self.stat_table.table_name, [])
        # thresholds = {item['feature']: float(item[pct_col]) for item in stats}
        input_features = [f.lower() for f in input_features]
        feature_data = results[input_features].apply(pd.to_numeric, errors='coerce')
        if direction == "low":
            thresholds = feature_data.quantile(1 - percent / 100.0)  # e.g. 5th percentile
            extreme_mask = (feature_data <= thresholds).any(axis=1)
        else:  # default "high"
            thresholds = feature_data.quantile(percent / 100.0)  # e.g. 95th percentile
            extreme_mask = (feature_data >= thresholds).any(axis=1)

        print(f"threshold: {thresholds.values}, matches: {extreme_mask.sum()}")
        return results[extreme_mask][['date', 'county'] + input_features]
        # thresholds = feature_data.quantile(percent/100.0)
        # extreme_results = (feature_data >= thresholds).any(axis=1)
        #
        # results = results[extreme_results][['date', 'county'] + input_features]
        #
        # return results


    def aggregation(self, results:pd.DataFrame, input_features:list, metric:str ) -> pd.DataFrame:
        """
        list=['count','sum','mean','min','max']
        Executes after time_window_filter for timeframe (and county if specified).
        Only for numerical fields, but might need to resolve for calendar years.
        Summarize values across counties or time.
        """
        input_features = [f.lower() for f in input_features]
        agg_df = results[input_features].apply(pd.to_numeric, errors='coerce') # careful of NaNs
        agg_results = agg_df.agg([metric])

        results = agg_results.T

        return results


    def normalization(self, results:pd.DataFrame, numerator, denominator) -> pd.DataFrame:
        """
        Executes after time_window_filter for timeframe (and county if specified).
        Scales feature(s) relative to population.
        """
        # norm_df = results[[numerator, denominator]].apply(pd.to_numeric, errors='coerce')
        # results[f"{numerator}_per_{denominator}"] = norm_df[numerator] / norm_df[denominator]
        # return results[['date', 'county', f"{numerator}_per_{denominator}"]]
        numerator = numerator.lower()
        denominator = denominator.lower()
        norm_df = results[[numerator, denominator]].apply(pd.to_numeric, errors='coerce')
        ratio_col = f"{numerator}_per_{denominator}"
        results[ratio_col] = norm_df[numerator] / norm_df[denominator]

        # only include date/county if they exist
        base_cols = [c for c in ['date', 'county'] if c in results.columns]
        return results[base_cols + [ratio_col]]
        # norm_df = results[input_features + ['total_pop']].apply(pd.to_numeric, errors='coerce')
        #
        # pop_cols = []
        #
        # for f in input_features:
        #     pop_feature = f"{f}_per_capita"
        #     results[pop_feature] = norm_df[f] / norm_df['total_pop']
        #     pop_cols.append(pop_feature)
        #
        # results = results[['date', 'county'] + pop_cols]

        return results