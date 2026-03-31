from typing import Optional
import boto3
import pandas as pd
from boto3.dynamodb.conditions import Key

class DynamoDB_Retrieval_Tool:
    def __init__(self):
        self.dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
        self.table = self.dynamodb.Table('demand_hist')
        self.stat_table = self.dynamodb.Table('summary_stats')
        self.forecast = self.dynamodb.Table('demand_forecast')
        self.all_counties = [
            'Alameda', 'Alpine', 'Amador', 'Butte', 'Calaveras', 'Colusa',
            'Contra Costa', 'Del Norte', 'El Dorado', 'Fresno', 'Glenn',
            'Humboldt', 'Imperial', 'Inyo', 'Kern', 'Kings', 'Lake', 'Lassen',
            'Los Angeles', 'Madera', 'Marin', 'Mariposa', 'Mendocino', 'Merced', 
            'Modoc', 'Mono', 'Monterey', 'Napa', 'Nevada', 'Orange', 'Placer', 
            'Plumas', 'Riverside', 'Sacramento', 'San Benito', 'San Bernardino', 
            'San Diego', 'San Francisco', 'San Joaquin', 'San Luis Obispo', 'San Mateo', 
            'Santa Barbara', 'Santa Clara', 'Santa Cruz', 'Shasta', 'Sierra', 'Siskiyou', 
            'Solano', 'Sonoma', 'Stanislaus', 'Sutter', 'Tehama', 'Trinity', 'Tulare', 
            'Tuolumne', 'Ventura', 'Yolo', 'Yuba'
        ]
        self.hist_features = {
            'total_daily_electricity_usage',
            'area','per_capita_personal_income_adjusted', 'total_pop',
            'hdd65', 'cdd65', 'tavg_k', 'tmin_k', 'dpt_morning_k_mean',
            'dpt_afternoon_k_mean', 'spfh_peak_kgkg_mean',
            'cloud_cover_pct_mean', 'wind_low_ms_mean', 'wind_peak_ms_mean',
            'cuml_utility_cap', 'bev', 'est_median_income', 'date', 'month', 'hour_of_max'
        }
        self.pred_feature = {'model','avg_pred_mwh', 'max_pred_mwh', 'std_pred_mwh'}


    def time_window_filter(self, features: list, start_date:str='2018-01-01', end_date:str='2040-12-31', counties:Optional[list] = None, predict:Optional[bool] = None) -> pd.DataFrame:
        """
        Filters on dates and county if present. Pass counties as list.
        Prediction (forecast) = True
        """
        results = []
        features = [f.lower() for f in features]
        selected_counties = counties if counties else self.all_counties

        if predict:
            pkeys = [f"{county}_{m}" for m in ['ssp245', 'ssp370'] for county in selected_counties]

            for pk in pkeys:
                filter_expr = Key('partition_key').eq(pk) & Key('date').between(start_date, end_date)

                kwargs = {
                    'KeyConditionExpression': filter_expr,
                    'ProjectionExpression': 'county, #d, ' + ', '.join(f'#{f}' for f in features),
                    'ExpressionAttributeNames': {'#d': 'date', **{f'#{f}': f for f in features}}
                }
                while True:
                    response = self.forecast.query(**kwargs)
                    results.extend(response.get('Items',[]))

                    last_key = response.get('LastEvaluatedKey')
                    if not last_key:
                        break
                    kwargs['ExclusiveStartKey'] = last_key

            df = pd.DataFrame(results)
            df = df.rename(columns={'max_pred_mwh': 'peak_pred_mwh'})
            features =['peak_pred_mwh' if f == 'max_pred_mwh' else f for f in features]

        else:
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

        # Convert Decimal types from DynamoDB to float
        from decimal import Decimal
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].apply(lambda x: float(x) if isinstance(x, Decimal) else x)
        # Fill missing feature columns (sparse DynamoDB items won't have all attributes)
        for f in features:
            if f not in df.columns:
                df[f] = None  # or pd.NA
            else:
                df[f] = pd.to_numeric(df[f], errors='ignore')
 
        return df
    
            # filter = Key('county').eq(county) & Key('date').between(start_date, end_date)
            # response = self.table.query(KeyConditionExpression=filter,
            #                             ProjectionExpression='county, #d, ' + ', '.join(f'#{f}' for f in features),
            #                             ExpressionAttributeNames={'#d': 'date', **{f'#{f}': f for f in features}}
            #                             )
            # results.extend(response.get('Items',[]))

            #results = pd.DataFrame(results)

            #return results
    

    def extreme_event_subset(self, results:pd.DataFrame, input_features:list, percent:int=95, direction:str="high", group_by:str | None = None) -> pd.DataFrame:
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
        feature_data = results[input_features].apply(pd.to_numeric, errors='ignore')

        if direction == "low": # e.g. 5th percentile
            if group_by:
                thresholds = feature_data.groupby(results[group_by]).transform(lambda x: x.quantile(1 - percent / 100.0))
            else:
                thresholds = feature_data.quantile(1 - percent / 100.0)
            extreme_mask = (feature_data <= thresholds).any(axis=1)

        else:  # default "high"
            if group_by:
                thresholds = feature_data.groupby(results[group_by]).transform(lambda x: x.quantile(percent / 100.0))
            else:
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

    def aggregation(self, results:pd.DataFrame, input_features:list, metric:str, group_by:str | None = None) -> pd.DataFrame:
        """
        list=['count','sum','mean','min','max']
        Executes after time_window_filter for timeframe (and county if specified).
        Only for numerical fields, but might need to resolve for calendar years.
        Summarize values across counties or time.
        """
        input_features = [f.lower() for f in input_features]
        agg_df = results[input_features].apply(pd.to_numeric, errors='ignore') # careful of NaNs

        if group_by:
            agg_results = agg_df.groupby(results[group_by]).agg(metric)
        else:
            agg_results = agg_df.agg([metric])

        results = agg_results
        return results


    def normalization(self, results:pd.DataFrame, numerator:str, denominator:str, group_by:str | None = None) -> pd.DataFrame:
        """
        Executes after time_window_filter for timeframe (and county if specified).
        Scales feature(s) relative to population.
        """
        # norm_df = results[[numerator, denominator]].apply(pd.to_numeric, errors='coerce')
        # results[f"{numerator}_per_{denominator}"] = norm_df[numerator] / norm_df[denominator]
        # return results[['date', 'county', f"{numerator}_per_{denominator}"]]
        numerator = numerator.lower()
        denominator = denominator.lower()
        norm_df = results[[numerator, denominator]].apply(pd.to_numeric, errors='ignore')
        ratio_col = f"{numerator}_per_{denominator}"

        if group_by:
            num = norm_df.groupby(results[group_by])[numerator].transform('sum')
            denom = norm_df.groupby(results[group_by])[denominator].transform('sum')
            results[ratio_col] = num/denom
        else:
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


    def predict_call(self, results) -> pd.DataFrame:
        """
        Executes after time_window_filter for timeframe (and county if specified).
        Scales feature(s) relative to population.
        """
        results['date'] = pd.to_datetime(results['date'])
        df = results.copy()
        df["year"] = df["date"].dt.year
        df['threshold'] = df.groupby(['model', 'year'])['peak_pred_mwh'].transform(lambda x: x.quantile(0.99))
        top_1pct = df[df['peak_pred_mwh'] >= df['threshold']]
        df = top_1pct.groupby(['model', 'year'])['peak_pred_mwh'].mean().reset_index()
        df = df.rename(columns={'peak_pred_mwh': 'top1pct_mean'})
        return df
