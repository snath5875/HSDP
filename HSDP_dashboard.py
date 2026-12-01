# HSDP - Hyperlocal Supply-Demand Predictor : dashboard


import os
import json
import numpy as np
import pandas as pd
import joblib
import sklearn
import streamlit as st
from datetime import date

st.set_page_config(page_title='HSDP Dashboard', layout='wide')

# ------------------------------------------------------------------
# 1. load the files
# ------------------------------------------------------------------

folder = os.path.dirname(os.path.abspath(__file__))


def path(name):
    return os.path.join(folder, name)


need = ['HSDP_clean_dataset.csv', 'holiday_calendar.csv', 'hsdp_model.pkl', 'hsdp_features.pkl',
        'hsdp_item_error.csv', 'hsdp_feature_importance.csv', 'hsdp_model_comparison.csv',
        'hsdp_metrics.json', 'hsdp_drift_log.csv']
missing = [f for f in need if not os.path.exists(path(f))]
if missing:
    st.error('These files are missing: ' + ', '.join(missing))
    st.write('Looked in this folder: ' + folder)
    st.write('Put HSDP_dashboard.py and all the files of HSDP_Project.zip together in one folder. '
             'If you only have the notebook, run it once (Kernel > Restart & Run All), it makes these files.')
    st.stop()

clean = pd.read_csv(path('HSDP_clean_dataset.csv'), parse_dates=['date'])
holiday = pd.read_csv(path('holiday_calendar.csv'), parse_dates=['date'])
item_error = pd.read_csv(path('hsdp_item_error.csv'))
importance = pd.read_csv(path('hsdp_feature_importance.csv'), index_col=0)
comparison = pd.read_csv(path('hsdp_model_comparison.csv'), index_col=0)
drift_log = pd.read_csv(path('hsdp_drift_log.csv'), parse_dates=['date'])
metrics = json.load(open(path('hsdp_metrics.json')))
try:
    model = joblib.load(path('hsdp_model.pkl'))
    info = joblib.load(path('hsdp_features.pkl'))
except Exception as e:
    st.error('The model file could not be opened: ' + str(e))
    st.write('This usually means scikit-learn on this computer is a different version. '
             'Run the notebook once here (Restart & Run All) to make a new hsdp_model.pkl.')
    st.stop()
features = info['features']
if info.get('sklearn_version') != sklearn.__version__:
    st.warning('The model was saved with scikit-learn ' + str(info.get('sklearn_version')) +
               ', this computer has ' + sklearn.__version__ + '. If anything looks wrong, run the notebook again.')

DAYS = int(info.get('forecast_days', 7))        # number of days we forecast

fest_dates = pd.to_datetime(holiday['date']).sort_values().reset_index(drop=True)
demand_table = clean.pivot_table(index='date', columns=['product', 'area'], values='demand')
stock_table = clean.pivot_table(index='date', columns=['product', 'area'], values='stock')
price_map = clean.groupby('product')['price'].first()


# ------------------------------------------------------------------
# 2. forecast (same steps as section 8 of the notebook)
# ------------------------------------------------------------------
def festival_features(d):
    after = fest_dates[fest_dates >= d]
    before = fest_dates[fest_dates <= d]
    to_next = (after.iloc[0] - d).days if len(after) > 0 else 60
    since_last = (d - before.iloc[-1]).days if len(before) > 0 else 60
    near = ((fest_dates >= d - pd.Timedelta(days=7)) & (fest_dates <= d + pd.Timedelta(days=7))).sum()
    return min(to_next, 60), min(since_last, 60), int(near)


def forecast_next_days(n_days=7):
    hist = demand_table.copy()
    last_stock = stock_table.iloc[-1]
    out = []
    for step in range(1, n_days + 1):
        day = hist.index[-1] + pd.Timedelta(days=1)
        rows = pd.DataFrame({
            'lag1': hist.iloc[-1],
            'lag7': hist.iloc[-7],
            'lag14': hist.iloc[-14],
            'rm7': hist.iloc[-7:].mean(),
            'rm14': hist.iloc[-14:].mean(),
            'rm28': hist.iloc[-28:].mean(),
            'rstd7': hist.iloc[-7:].std(),
            'stock_lag1': last_stock,
        }).reset_index()

        fest = festival_features(day)
        rows['dow'] = day.dayofweek
        rows['is_weekend'] = int(day.dayofweek >= 5)
        rows['month'] = day.month
        rows['week_of_year'] = int(day.isocalendar()[1])
        rows['day_of_month'] = day.day
        rows['is_festival'] = int(day in set(fest_dates))
        rows['days_to_fest'], rows['days_since_fest'], rows['fest_density'] = fest
        rows['product_code'] = rows['product'].map(info['product_code'])
        rows['area_code'] = rows['area'].map(info['area_code'])
        rows['price'] = rows['product'].map(price_map)

        pred = np.clip(model.predict(rows[features]), 0, None)
        hist.loc[day] = pred
        rows['date'] = day
        rows['day_ahead'] = step
        rows['predicted'] = pred.round(1)
        out.append(rows[['date', 'day_ahead', 'product', 'area', 'predicted']])
    return pd.concat(out, ignore_index=True)


@st.cache_data
def get_forecast(model_time, start_day):
    # model_time is only used so that the forecast is made again when hsdp_model.pkl changes
    # days between the last sales date and the start day are estimated first, then dropped
    last_day = demand_table.index[-1]
    gap_days = (start_day - last_day).days - 1
    all_days = forecast_next_days(gap_days + DAYS)
    out = all_days[all_days['date'] >= start_day].copy()
    out['day_ahead'] = out['day_ahead'] - gap_days
    return out, gap_days


def make_plan(fc):
    # stock plan = forecast of the days + safety stock (same as the notebook)
    plan = fc.groupby(['product', 'area'])['predicted'].sum().rename('forecast_total').reset_index()
    plan = plan.merge(item_error, on=['product', 'area'])
    plan['safety_stock'] = (1.28 * plan['rmse'] * np.sqrt(DAYS)).round(0)
    plan['suggested_stock'] = np.ceil(plan['forecast_total'] + plan['safety_stock']).astype(int)
    plan['forecast_total'] = plan['forecast_total'].round(0).astype(int)
    plan['safety_stock'] = plan['safety_stock'].astype(int)
    return plan


@st.cache_data
def festival_effect():
    # average demand index (demand / usual demand of the item) by days left to the next festival
    index = clean['demand'] / clean.groupby(['product', 'area'])['demand'].transform('mean')
    per_day = index.groupby(clean['date']).mean()
    rows = []
    for d, v in per_day.items():
        after = fest_dates[fest_dates >= d]
        rows.append([(after.iloc[0] - d).days if len(after) > 0 else 99, v])
    table = pd.DataFrame(rows, columns=['days_to_next_festival', 'demand_index'])
    return table.groupby('days_to_next_festival')['demand_index'].mean().loc[0:10]


# ------------------------------------------------------------------
# 3. sidebar
# ------------------------------------------------------------------
st.sidebar.title('HSDP')
st.sidebar.caption('Hyperlocal Supply-Demand Predictor')

page = st.sidebar.radio('Page', ['Overview', 'Sales and features', str(DAYS) + '-day forecast', 'Stock plan',
                                 'Combined ' + str(DAYS) + ' days', 'Festival calendar', 'Model and drift'])
area = st.sidebar.selectbox('Area', sorted(clean['area'].unique()))
product = st.sidebar.selectbox('Product', sorted(clean['product'].unique()))

last_day = demand_table.index[-1]
first_possible = last_day + pd.Timedelta(days=1)
default_start = max(pd.Timestamp(date.today()), first_possible)
start_choice = st.sidebar.date_input('Forecast start date', value=default_start.date(),
                                     min_value=first_possible.date(),
                                     max_value=(default_start + pd.Timedelta(days=60)).date())
start_day = pd.Timestamp(start_choice)
forecast, gap_days = get_forecast(os.path.getmtime(path('hsdp_model.pkl')), start_day)
plan = make_plan(forecast)

item = clean[(clean['area'] == area) & (clean['product'] == product)].set_index('date')
item_fc = forecast[(forecast['area'] == area) & (forecast['product'] == product)].set_index('date')

# festivals that fall inside the forecast days
end_day = start_day + pd.Timedelta(days=DAYS - 1)
fest_now = holiday[(holiday['date'] >= start_day) & (holiday['date'] <= end_day)]

# ------------------------------------------------------------------
# 4. pages
# ------------------------------------------------------------------
if page == 'Overview':
    st.title('Hyperlocal Supply-Demand Predictor')
    st.write('Predicts the demand of the next ' + str(DAYS) + ' days for small shops and suggests how much stock to keep.')

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric('Rows of data', len(clean))
    c2.metric('Products', clean['product'].nunique())
    c3.metric('Areas', clean['area'].nunique())
    c4.metric('Data from', str(clean['date'].min().date()))
    c5.metric('Data until', str(clean['date'].max().date()))

    st.write('Latest sales in the data: **' + str(last_day.date()) + '** | forecast starts from: **' + str(start_day.date()) + '**')
    if len(fest_now) > 0:
        names = ', '.join(r['festival_name'] + ' (' + str(r['date'].date()) + ')' for _, r in fest_now.iterrows())
        st.info('Festival / holiday in the forecast days: ' + names)

    st.subheader('Model result (last 90 days kept for testing)')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('R2 score', metrics['test_R2'])
    c2.metric('Accuracy (100 - MAPE)', str(metrics['accuracy_100_minus_MAPE']) + ' %')
    c3.metric('High demand precision', metrics['high_demand_precision'])
    c4.metric(str(DAYS) + '-day forecast accuracy', str(metrics['forecast7_accuracy_100_minus_MAPE']) + ' %')
    st.caption('Model: ' + metrics['model'] + ' | trained until ' + metrics['trained_until'])

    st.subheader('Last rows of the clean data')
    st.dataframe(clean.tail(10))

elif page == 'Sales and features':
    st.title('Sales and features')
    st.write('Selected item: **' + product + '** in **' + area + '**')

    st.subheader('Daily demand')
    chart = pd.DataFrame({'demand': item['demand'], '7 day average': item['demand'].rolling(7).mean()})
    st.line_chart(chart)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader('Average demand by weekday')
        week = item.groupby('day_of_week')['demand'].mean()
        week = week.reindex(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])
        st.bar_chart(week)
    with c2:
        st.subheader('Average demand by month')
        month = item.groupby(item.index.to_period('M').astype(str))['demand'].mean()
        st.bar_chart(month)

    st.subheader('Festival day and normal day')
    fest_avg = item.groupby('is_festival')['demand'].mean()
    c1, c2 = st.columns(2)
    c1.metric('Normal day (average)', round(fest_avg.get(0, 0), 1))
    c2.metric('Festival / holiday (average)', round(fest_avg.get(1, 0), 1))

    st.subheader('Features of the model')
    meaning = {
        'rm28': 'average demand of the last 28 days (normal level of the item)',
        'rm14': 'average demand of the last 14 days',
        'rm7': 'average demand of the last 7 days',
        'rstd7': 'how much the demand moved in the last 7 days',
        'lag1': 'demand of yesterday',
        'lag7': 'demand of the same day last week',
        'lag14': 'demand of the same day two weeks ago',
        'is_weekend': '1 for Saturday and Sunday',
        'dow': 'day of week (Monday = 0)',
        'is_festival': '1 if the day is in the holiday list',
        'days_to_fest': 'days to the next festival',
        'days_since_fest': 'days since the last festival',
        'fest_density': 'number of festivals within 7 days before / after',
        'month': 'month number',
        'week_of_year': 'week number of the year',
        'day_of_month': 'day of the month',
        'product_code': 'product as a number',
        'area_code': 'area as a number',
        'price': 'price of the product',
        'stock_lag1': 'stock of yesterday',
    }
    imp = importance.copy()
    imp['meaning'] = [meaning.get(f, '') for f in imp.index]
    imp['importance_%'] = (imp['importance'] * 100).round(2)
    st.bar_chart(imp['importance_%'])
    st.dataframe(imp[['importance_%', 'selected', 'meaning']])
    st.caption('selected = True means the feature is used in the final model (importance of 1 % or more).')

elif page == str(DAYS) + '-day forecast':
    st.title(str(DAYS) + '-day demand forecast')
    st.write('Selected item: **' + product + '** in **' + area + '**')

    if gap_days > 0:
        st.info('The sales data ends on ' + str(last_day.date()) + '. The ' + str(gap_days) +
                ' days between that date and ' + str(start_day.date()) + ' have no real sales, they are estimated by the model first, '
                'so this forecast is less sure than a forecast made right after the data. Add the new sales to the csv and run the notebook to fix this.')
    if len(fest_now) > 0:
        names = ', '.join(r['festival_name'] + ' (' + str(r['date'].date()) + ')' for _, r in fest_now.iterrows())
        st.info('Festival / holiday in these days: ' + names + '. The model uses it for the forecast.')

    c1, c2, c3 = st.columns(3)
    c1.metric('First day (' + str(item_fc.index[0].date()) + ')', round(item_fc['predicted'].iloc[0], 1))
    c2.metric('Total of ' + str(DAYS) + ' days', round(item_fc['predicted'].sum(), 0))
    c3.metric('Highest day', str(item_fc['predicted'].idxmax().date()))

    past = item['demand'].iloc[-30:]
    chart = pd.DataFrame({'actual (last 30 days)': past, 'forecast (next ' + str(DAYS) + ' days)': item_fc['predicted']})
    st.line_chart(chart)

    table = item_fc[['day_ahead', 'predicted']].copy()
    table['weekday'] = table.index.day_name()
    st.dataframe(table)
    st.download_button('Download this forecast (csv)', table.to_csv(),
                       file_name='forecast_' + product.replace(' ', '_') + '_' + area.replace(' ', '_') + '.csv')
    gap_acc = metrics.get('gap_forecast_accuracy_100_minus_MAPE')
    text = ('Forecast is made day by day: the answer of day 1 is used to make day 2 and so on. '
            'Test accuracy of a ' + str(DAYS) + '-day forecast made right after the data: ' + str(metrics['forecast7_accuracy_100_minus_MAPE']) + ' %.')
    if gap_acc is not None:
        text = text + (' After a gap of ' + str(metrics['gap_days']) + ' days with no data: ' + str(gap_acc) + ' %.')
    st.caption(text)

elif page == 'Stock plan':
    st.title('Stock plan for the next ' + str(DAYS) + ' days')

    view = st.radio('Show', ['Selected area', 'All areas together'], horizontal=True)
    if view == 'Selected area':
        st.write('Area: **' + area + '**')
        show = plan[plan['area'] == area]
        file_name = 'stock_plan_' + area.replace(' ', '_') + '.csv'
    else:
        st.write('All ' + str(plan['area'].nunique()) + ' areas added together')
        show = plan.groupby('product')[['forecast_total', 'safety_stock', 'suggested_stock']].sum().reset_index()
        file_name = 'stock_plan_all_areas.csv'

    show = show.sort_values('suggested_stock', ascending=False)
    st.bar_chart(show.set_index('product')['suggested_stock'])
    table = show[['product', 'forecast_total', 'safety_stock', 'suggested_stock']].rename(
        columns={'forecast_total': 'forecast_' + str(DAYS) + '_days'})
    st.dataframe(table)
    st.download_button('Download this table (csv)', table.to_csv(index=False), file_name=file_name)
    st.caption('suggested stock = forecast of ' + str(DAYS) + ' days + safety stock. Safety stock = 1.28 x typical error x square root of ' + str(DAYS) +
               ' (about 90 % chance that the stock is enough).')

elif page == 'Combined ' + str(DAYS) + ' days':
    st.title('Combined ' + str(DAYS) + '-day demand and stock')
    st.write('Demand and stock together for the next ' + str(DAYS) + ' days (' + str(start_day.date()) + ' to ' + str(end_day.date()) + ').')

    view = st.radio('Show', ['All areas and all products', 'Selected area (all products)',
                             'Selected product (all areas)', 'Selected item only'], horizontal=True)
    fc = forecast
    pl = plan
    if view == 'Selected area (all products)':
        fc = forecast[forecast['area'] == area]
        pl = plan[plan['area'] == area]
        st.write('Area: **' + area + '**')
    elif view == 'Selected product (all areas)':
        fc = forecast[forecast['product'] == product]
        pl = plan[plan['product'] == product]
        st.write('Product: **' + product + '**')
    elif view == 'Selected item only':
        fc = forecast[(forecast['area'] == area) & (forecast['product'] == product)]
        pl = plan[(plan['area'] == area) & (plan['product'] == product)]
        st.write('Item: **' + product + '** in **' + area + '**')

    daily = fc.groupby('date')['predicted'].sum()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Demand of ' + str(DAYS) + ' days', int(round(daily.sum())))
    c2.metric('Safety stock', int(pl['safety_stock'].sum()))
    c3.metric('Suggested stock', int(pl['suggested_stock'].sum()))
    c4.metric('Busiest day', str(daily.idxmax().date()))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader('Demand of every day')
        st.bar_chart(daily.round(0))
    with c2:
        st.subheader('Demand added up and suggested stock')
        added = pd.DataFrame({'demand added up': daily.cumsum().round(0),
                              'suggested stock': float(pl['suggested_stock'].sum())})
        st.line_chart(added)

    st.subheader('Demand of every day, by product')
    by_product = fc.pivot_table(index='product', columns='date', values='predicted', aggfunc='sum')
    by_product.columns = [c.strftime('%d %b') for c in by_product.columns]
    by_product = by_product.round(0).astype(int)
    by_product['total demand'] = by_product.sum(axis=1)
    by_product['suggested stock'] = pl.groupby('product')['suggested_stock'].sum()
    by_product.loc['TOTAL'] = by_product.sum()
    st.dataframe(by_product)
    st.download_button('Download this table (csv)', by_product.to_csv(), file_name='combined_' + str(DAYS) + '_days.csv')

    if fc['area'].nunique() > 1:
        st.subheader('Demand of every day, by area')
        by_area = fc.pivot_table(index='area', columns='date', values='predicted', aggfunc='sum')
        by_area.columns = [c.strftime('%d %b') for c in by_area.columns]
        by_area = by_area.round(0).astype(int)
        by_area['total demand'] = by_area.sum(axis=1)
        by_area['suggested stock'] = pl.groupby('area')['suggested_stock'].sum()
        by_area.loc['TOTAL'] = by_area.sum()
        st.dataframe(by_area)

    st.caption('Suggested stock of a group = sum of the suggested stock of every item in the group '
               '(forecast + safety stock, see page Stock plan).')

elif page == 'Festival calendar':
    st.title('Festival calendar')
    st.write('The model knows these festival and holiday dates. Demand goes up on the festival day and in the days before it, '
             'so every date in the list changes the forecast. (T) = date depends on the moon, it can move by one day.')

    today = pd.Timestamp(date.today())
    cal = holiday.copy()
    cal['weekday'] = cal['date'].dt.day_name()
    cal['days_from_today'] = (cal['date'] - today).dt.days

    coming = cal[cal['days_from_today'] >= 0].head(3)
    if len(coming) > 0:
        st.subheader('Next festivals')
        cols = st.columns(len(coming))
        for col, (_, r) in zip(cols, coming.iterrows()):
            when = 'today' if r['days_from_today'] == 0 else 'in ' + str(r['days_from_today']) + ' days'
            col.metric(r['festival_name'], str(r['date'].date()), when)

    years = [today.year, today.year + 1]
    tabs = st.tabs([str(y) for y in years])
    for tab, y in zip(tabs, years):
        with tab:
            part = cal[cal['date'].dt.year == y].copy()
            part['date'] = part['date'].dt.date
            part['when'] = part['days_from_today'].apply(
                lambda n: 'today' if n == 0 else ('passed' if n < 0 else 'in ' + str(n) + ' days'))
            st.write(str(len(part)) + ' festivals / holidays in ' + str(y))
            st.dataframe(part[['date', 'weekday', 'festival_name', 'status', 'when']], hide_index=True)

    st.subheader('How festivals change the demand')
    st.bar_chart(festival_effect())
    st.caption('Average demand index (1.0 = usual demand of the item) by days left to the next festival. 0 = the festival day itself. '
               'The index is from the sales data of all products and areas.')
    st.caption('To change a date or add a festival of your city, edit the list in section 1 of the notebook and run the notebook again.')

else:
    st.title('Model and drift check')

    st.subheader('Model comparison (test data)')
    st.dataframe(comparison.round(3))

    st.subheader('Drift check')
    st.write('Average error of the last 14 days is compared with the normal error. If it is more than 1.3 times, the model should be retrained.')
    last = drift_log.dropna().iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric('14 day error (MAE)', round(last['rolling_14d_mae'], 2))
    c2.metric('Limit', round(last['limit'], 2))
    c3.metric('Status', last['status'])
    if last['status'] == 'OK':
        st.success('No drift. The model is working as expected.')
    else:
        st.warning('Drift found. Retrain the model (section 10 of the notebook).')

    st.line_chart(drift_log.set_index('date')[['daily_mae', 'rolling_14d_mae', 'limit']])

    st.subheader('All saved numbers')
    st.json(metrics)
