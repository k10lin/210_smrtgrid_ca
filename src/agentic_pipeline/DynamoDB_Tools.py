import boto3
import pandas as pd
from boto3.dynamodb.conditions import Key

class DynamoDB_Retrieval_Tool:
    def __init__(self):
        self.dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
        self.table = self.dynamodb.Table('demand_hist')
        self.stat_table = self.dynamodb.Table('summary_stats')
        self.all_counties = ['Alameda', 'Alpine', 'Amador', 'Butte', 'Calaveras', 'Colusa', 'Contra Costa', 'Del Norte', 'El Dorado', 'Fresno', 'Glenn', 'Humboldt', 'Imperial', 'Inyo', 'Kern', 'Kings', 'Lake', 'Lassen', 'Los Angeles', 'Madera', 'Marin', 'Mariposa', 'Mendocino', 'Merced', 'Modoc', 'Mono', 'Monterey', 'Napa', 'Nevada', 'Orange', 'Placer', 'Plumas', 'Riverside', 'Sacramento', 'San Benito', 'San Bernardino', 'San Diego', 'San Francisco', 'San Joaquin', 'San Luis Obispo', 'San Mateo', 'Santa Barbara', 'Santa Clara', 'Santa Cruz', 'Shasta', 'Sierra', 'Siskiyou', 'Solano', 'Sonoma', 'Stanislaus', 'Sutter', 'Tehama', 'Trinity', 'Tulare', 'Tuolumne', 'Ventura', 'Yolo', 'Yuba']


    def time_window_filter(self, features: list, start_date:str='2018-01-01', end_date:str='2024-12-31', counties:list | None = None) -> pd.DataFrame:
        """
        Filters on dates and county if present. Pass counties as list.
        """
        results = []

        selected_counties = counties if counties else self.all_counties

        for county in selected_counties:
            filter = Key('county').eq(county) & Key('date').between(start_date, end_date)
            response = self.table.query(KeyConditionExpression=filter,
                                        ProjectionExpression='county, #d, ' + ', '.join(f'#{f}' for f in features),
                                        ExpressionAttributeNames={'#d': 'date', **{f'#{f}': f for f in features}}
                                        )
            results.extend(response.get('Items',[]))

        results = pd.DataFrame(results)

        return results
    

    def extreme_event_subset(self, results:pd.DataFrame, input_features:list, percent:int=95) -> pd.DataFrame:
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

        feature_data = results[input_features].apply(pd.to_numeric, errors='coerce')
        thresholds = feature_data.quantile(percent/100.0)
        extreme_results = (feature_data >= thresholds).any(axis=1)

        results = results[extreme_results][['date', 'county'] + input_features]
        
        return results


    def aggregation(self, results:pd.DataFrame, input_features:list, metric:str ) -> pd.DataFrame:
        """
        list=['count','sum','mean','min','max']
        Executes after time_window_filter for timeframe (and county if specified).
        Only for numerical fields, but might need to resolve for calendar years.
        Summarize values across counties or time.
        """
        agg_df = results[input_features].apply(pd.to_numeric, errors='coerce') # careful of NaNs
        agg_results = agg_df.agg([metric])

        results = agg_results.T

        return results


    def normalization(self, results:pd.DataFrame, numerator, denominator) -> pd.DataFrame:
        """
        Executes after time_window_filter for timeframe (and county if specified).
        Scales feature(s) relative to population.
        """
        norm_df = results[[numerator, denominator]].apply(pd.to_numeric, errors='coerce')
        results[f"{numerator}_per_{denominator}"] = norm_df[numerator] / norm_df[denominator]
        return results[['date', 'county', f"{numerator}_per_{denominator}"]]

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