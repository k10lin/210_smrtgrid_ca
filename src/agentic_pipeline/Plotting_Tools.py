import base64
import io

import pandas as pd
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
sns.set_theme(style='darkgrid')

class Plotting_Tool:
    def _to_base_64(self, fig):
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight')
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode()
        plt.close(fig)
        return b64
    @staticmethod
    def _titles(ax, title='', xlabel='', ylabel='', figsize=(10, 6)):
    
        num_labels = len(ax.get_xticklabels())

        # trying to use dynamic figure size depending on number of labels
        calc_width = 8 + max(0, (num_labels - 10) * 0.3)
        final_width = min(calc_width, 20) 
        ax.figure.set_size_inches(final_width, 6)

        # labels
        ax.set_title(title, pad=10)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)

        # legend (had to look this up - might have issues)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            num_cols = 2 if len(labels) > 15 else 1
            ax.legend(handles, labels, loc='upper left', bbox_to_anchor=(1.02, 1), ncol=num_cols, fontsize='small', frameon=False)

        # dynamic label font size to avoid overlapping text
        num_labels = len(ax.get_xticklabels())
        font_size = 7 if num_labels > 40 else 8 if num_labels > 20 else 10
        ax.tick_params(axis='x', labelrotation=90, labelsize=font_size)
        ax.tick_params(axis='y', labelsize=font_size)
        
        for label in ax.get_xticklabels():
            label.set_horizontalalignment('center')

        ax.figure.subplots_adjust(left=0.2, right=0.8, bottom=0.15, top=0.9)

    # ---------------------- Graphs ----------------------

    def plot_distribution(self, results:pd.DataFrame, features:list, group_by:str | None = None, bins:int = 50, stat:str = "count") -> None: # count, density, probability, percent, frequency
        """
        Histogram for count, density, probability, percent, and frequency.
        Can be grouped if needed - this feature kind of sucks because all the columns have high variation.
        Results are based on output from time_window_filter.
        """
        df = results.copy()
        df[features] = df[features].apply(pd.to_numeric, errors='coerce')

        for feat in features:
            fig, ax = plt.subplots()
            sns.histplot(data=df, x=feat, hue=group_by, bins=bins, kde=True, stat=stat, alpha=0.5, ax=ax)
            self._titles(ax, title=f"Distribution of {feat.replace('_', ' ').title()}", xlabel=feat,
                         ylabel=stat.capitalize())

            #self._titles(ax, title=f'Distribution of {feat.replace('_', ' ').title()}', xlabel=feat, ylabel=stat.capitalize())
            #plt.show()
        return self._to_base_64(fig)


    def plot_scatter(self, results:pd.DataFrame, x:str, y:str = "total_daily_electricity_usage", group_by:str | None = None) -> None:
        """
        Scatter plot, can be grouped if needed.
        Results are based on output from time_window_filter.
        """
        cols = [x, y] + ([group_by] if group_by else [])
        df = results[cols].copy()
        df[[x, y]] = df[[x, y]].apply(pd.to_numeric, errors='coerce')
        df = df.dropna()
    
        fig, ax = plt.subplots()
    
        sns.scatterplot(data=df, x=x, y=y, hue=group_by, alpha=0.5, ax=ax)
        self._titles(ax, title=f"{y.replace('_', ' ').title()} vs {x.replace('_', ' ').title()}", xlabel=x, ylabel=y)

        #self._titles(ax, title=f'{y.replace('_', ' ').title()} vs {x.replace('_', ' ').title()}', xlabel=x, ylabel=y)
        #plt.show()
        return self._to_base_64(fig)


    def plot_box(self, results:pd.DataFrame, features:list, group_by:str | None = None) -> None:
        """
        Box + strip plots comparing each feature across the top-N groups (by median).
        Results are based on output from time_window_filter.
        """
        df = results.copy()
        df[features] = df[features].apply(pd.to_numeric, errors='coerce')
    
        for feat in features:
            if group_by:
                medians = df.groupby(group_by)[feat].median().nlargest(30)
                order = medians.index.tolist()
                subset = df[df[group_by].isin(order)]

                fig, ax = plt.subplots()
                sns.boxplot(data=results, x=group_by, y=feat, order=order, ax=ax)
                sns.stripplot(data=subset, x=group_by, y=feat, order=order, color='black', alpha=0.25, ax=ax)
                self._titles(ax, title=f"Box Comparison of {feat.replace('_', ' ').title()} by {group_by.replace('_', ' ').title()}", xlabel=group_by,
                             ylabel=feat)

                #self._titles(ax, title=f'Box Comparison of {feat.replace('_', ' ').title()} by {group_by.replace('_', ' ').title()}', xlabel=group_by, ylabel=feat)
            else:
                subset = df.sample(n=min(len(df), 1000), random_state=42)

                # grabbing min and max and adding it to the subset
                rows_min = df[df[feat] == df[feat].min()]
                rows_max = df[df[feat] == df[feat].max()]
                subset = pd.concat([subset, rows_min, rows_max]).drop_duplicates()
                
                fig, ax = plt.subplots()
                sns.boxplot(data=results, y=feat, ax=ax)
                sns.stripplot(data=subset, y=feat, color='black', alpha=0.25, ax=ax)
                self._titles(ax, title=f"Box Plot of {feat.replace('_', ' ').title()}", ylabel=feat)

                #self._titles(ax, title=f'Box Plot of {feat.replace('_', ' ').title()}', ylabel=feat)

            #plt.show()
        return self._to_base_64(fig)

    def plot_correlation_matrix(self, results:pd.DataFrame, features:list, method:str = 'spearman') -> None:
        """
        Correlation heatmap with pearson or spearman.
        Results are based on output from time_window_filter.
        """
        df = results[features].apply(pd.to_numeric, errors='coerce')
        corr = df.corr(method=method)
        mask = np.triu(np.ones_like(corr, dtype=bool))
    
        fig, ax = plt.subplots()
        sns.heatmap(
            corr, mask=mask, annot=True, fmt='.2f', center=0, vmin=-1, vmax=1, cmap = 'coolwarm',
            linewidths=0.5, square=True, ax=ax, annot_kws={'size': 8}, cbar_kws={'shrink': 0.8})
        self._titles(ax, title=f'Correlation Matrix ({method.capitalize()})')
        #plt.show()
        return self._to_base_64(fig)


    def plot_time_series(self, results:pd.DataFrame, features:list, group_by:str | None = None) -> None: # rolling_window:int | None = None
        """
        Line chart of feature over time.
        Results are based on output from time_window_filter.
        """
        df = results.copy()
        df['date'] = pd.to_datetime(df['date'])
        df[features] = df[features].apply(pd.to_numeric, errors='coerce')
        df = df.sort_values('date')
    
        for feat in features:
            fig, ax = plt.subplots()
            sns.lineplot(data=df, x='date', y=feat, hue=group_by, alpha=0.75, linewidth=1.2, ax=ax)
            self._titles(ax, title=f"Time-series Trend: {feat.replace('_', ' ').title()}", xlabel='Date',
                         ylabel=feat)

            #self._titles(ax, title=f'Time-series Trend: {feat.replace('_', ' ').title()}', xlabel='Date', ylabel=feat)
            #plt.show()
        return self._to_base_64(fig)

    def plot_extreme_events(self, results:pd.DataFrame, features:list, group_by:str | None = None, percent:int = 95) -> None:
        """
        Bar chart for extreme values (>95%).
        Results are based on output from time_window_filter.
        """
        df = results.copy()
        df[features] = df[features].apply(pd.to_numeric, errors='coerce').astype(float)

        thresholds = df[features].quantile(float(percent) / 100.0)
        is_extreme_mask = (df[features] >= thresholds).any(axis=1)
        extreme_df = df.loc[is_extreme_mask].copy()

        # return nothing if empty
        if extreme_df.empty:
            return None

        extreme_df['peak_val'] = extreme_df[features].max(axis=1)
        
        if group_by:
            total = df.groupby(group_by).size().reset_index(name='total')
            stats = extreme_df.groupby(group_by)['peak_val'].agg(['count', 'min', 'max']).reset_index()
            stats = stats.merge(total, on=group_by)
            stats = stats.sort_values('count', ascending=False)
        else:
            stats = pd.DataFrame([{
                'count': len(extreme_df),
                'total': len(df),
                'min': extreme_df['peak_val'].min(),
                'max': extreme_df['peak_val'].max()
            }])
        
        fig, ax = plt.subplots()
        sns.barplot(data=stats, x=group_by, y='count', palette='deep', ax=ax)
        
        for i, p in enumerate(ax.patches):
            row = stats.iloc[i]
            label = f"{int(row['count'])} events\nRange: {row['min']:.2f} - {row['max']:.2f}"
            
            ax.annotate(label, 
                (p.get_x() + p.get_width() / 2, p.get_height()), 
                ha='center', va='bottom', fontsize=10)

        ax.set_ylim(0, stats['count'].max() * 1.5) 
        self._titles(ax, title=f'Extreme Events (≥{percent}th pct)', xlabel=group_by, ylabel='Count')
        #plt.show()
        return self._to_base_64(fig)