# ClimateFEAT RAG — Gold Test Questions

105 questions covering all 20 corpus docs. Top 20 are the best end-to-end tests — they require retrieval across multiple docs and exercise the hardest RAG patterns (comparison, numerical lookup, synthesis).

---

## Top 20

1. What does ClimateFEAT project for CAISO peak demand in 2040 under SSP3-7.0, and how does it compare to the CEC's Planning and Local Reliability forecasts?
2. When does California's firm generation plus storage capacity enter deficit under ClimateFEAT projections?
3. How does ClimateFEAT handle humidity and heat stress differently from the CEC forecast?
4. Which CMIP6 model run projects the highest peak demand in 2040, and what does it project?
5. What is the capacity margin at 2040 for the SCE TAC area under ClimateFEAT projections?
6. What are the five input streams in the ClimateFEAT transformer and how does cross-attention fusion combine them?
7. How much battery storage does CAISO have, and why is the 4-hour duration a problem for multi-day heat waves?
8. Why do SSP3-7.0 and SSP2-4.5 projections converge through 2040, and what is the policy implication?
9. What is the population-weighted RMSE for ClimateFEAT and how does it compare to LightGBM and TimesFM?
10. Which county has the highest projected peak demand in 2040 and what percentage of the statewide peak does it represent?
11. How does ClimateFEAT's spatial resolution compare to the CEC's weather station approach?
12. What changed between the 2024 and 2025 IEPR forecasts, and what are known loads?
13. How are split counties like Kern and Los Angeles allocated between TAC areas?
14. What rolling aggregate features does ClimateFEAT use and why do they matter for heat waves?
15. What is the CEC's climate gap and how does ClimateFEAT address it?
16. How does the model perform during September heat wave events?
17. What is CAISO's total firm dispatchable capacity (generation + storage) and how does it compare to projected 2040 demand?
18. What are the top 5 counties by peak demand growth rate from 2025 to 2040?
19. What is RFP-25-803 and how does ClimateFEAT align with it?
20. How does ClimateFEAT's data center treatment differ from the CEC's additive load block approach?

---

## ClimateFEAT vs CEC Methodology

21. What is the difference between detrended and trend-retained climate projections?
22. How does ClimateFEAT's ensemble approach compare to the CEC's WRF runs?
23. How does ClimateFEAT position itself relative to the CEC forecast — replacement or complement?
24. Why can't the CEC's econometric models handle nonstationary climate inputs?
25. How does ClimateFEAT capture nonlinear interactions that the CEC models miss?

## CEC Institutional Context

26. What three agencies consume the CEC demand forecast and for what purposes?
27. What is the difference between the Planning Forecast and Local Reliability Scenario?
28. What is the Demand Analysis Working Group?
29. What is the three-agency cascade in California's energy planning?

## CEC 2024 IEPR

30. What WRF model runs did the CEC use for the 2024 IEPR?
31. What four new WRF model runs became available but were not used?
32. How does the CEC categorize data center applications by confidence level?
33. How were BTM PV capacity factors revised in the 2024 IEPR?
34. What is the CEC's approach to peak weather variants?
35. What percentage of projected data center load growth by 2040 is in PG&E territory?

## CEC 2025 IEPR

36. What is the CAISO peak demand forecast for 2040 under planning with known loads?
37. What are known loads and why were they added in the 2025 IEPR?
38. What is the biggest driver of CAISO peak demand through 2045?
39. Did the 2025 IEPR change the climate methodology?
40. How did the known loads methodology change in the December 2025 update?

## ClimateFEAT Architecture

41. What is the embedding dimension and number of attention heads?
42. How does the Infrastructure stream differ from the other four streams?
43. What is the county embedding dimension?
44. What is the prediction head architecture?

## Features and Engineering

45. What is dpd_k and how is it derived?
46. How are population-weighted features computed from URMA data?
47. What is the 2017 baseline feature and why was 2017 chosen?
48. What features go into the heat wave stream?
49. How are degree days computed in ClimateFEAT?
50. What data center features does ClimateFEAT use?
51. What is the target variable and how is it defined?
52. How does ClimateFEAT handle the day of week encoding?

## Model Performance

53. How does the transformer compare to LightGBM on the test set?
54. What are the known limitations and error patterns in ClimateFEAT?
55. What is the model's performance on Los Angeles County?
56. How does error vary by demand level?
57. What are the worst 20 predictions and what do they have in common?

## SSP Scenarios

58. Which CMIP6 models are in the SSP370 ensemble?
59. Which CMIP6 models are in the SSP245 ensemble?
60. What is the LOCA2 downscaling method and what resolution does it produce?
61. What is the ensemble asymmetry between SSP370 and SSP245?
62. How many ensemble runs does each SSP scenario have?

## Data Pipeline

63. How does the URMA-to-county spatial aggregation pipeline work?
64. What is the difference between area-mean and population-weighted aggregation?
65. What is URMA and what spatial resolution does it provide?
66. How does LOCA2 CMIP6 processing differ from URMA processing?

## Statewide Projections

67. What does ClimateFEAT project for statewide peak demand in 2030 under SSP3-7.0?
68. What is the ensemble spread (10th to 90th percentile) for 2040 statewide peak under SSP3-7.0?
69. What is the projected growth rate from 2025 to 2040 under SSP3-7.0?
70. How does the SSP2-4.5 statewide projection compare to SSP3-7.0 at 2040?

## County Projections

71. What are the top 5 counties by peak demand in 2040 under SSP3-7.0?
72. What is Riverside County's projected peak demand in 2040?
73. What is the ensemble uncertainty range for Los Angeles County in 2040?
74. Which counties show the fastest growth from 2025 to 2040?

## TAC Area Projections

75. What does ClimateFEAT project for PG&E TAC peak demand in 2040?
76. What is SCE TAC's share of CAISO peak demand?
77. What is SDG&E's projected TAC area peak demand in 2040?
78. How does LADWP's projected peak compare to SDG&E's?
79. What is the growth rate for SCE TAC area demand from 2025 to 2040?

## ClimateFEAT vs CEC Peak Numbers

80. How does ClimateFEAT's 2040 CAISO projection compare to CEC Planning + Known Loads?
81. Which TAC area shows the largest divergence between ClimateFEAT and CEC projections?
82. How does ClimateFEAT's growth rate compare to the CEC's through 2040?
83. Does ClimateFEAT project higher or lower CAISO peak demand than the CEC at 2030?

## CMIP6 Model Comparison

84. Which model projects the lowest peak demand in 2040 under SSP3-7.0?
85. What is the spread between the hottest and coolest model runs at 2040?
86. How does INM-CM5-0 compare to GFDL-ESM4?
87. How many individual runs are in the SSP3-7.0 ensemble?

## Peak Timing and Patterns

88. When does peak demand typically occur — which month?
89. How does the seasonal distribution of peak days change between the 2020s and 2030s?
90. What percentage of statewide peak demand comes from Los Angeles County?

## Energy Storage

91. How much total battery storage does California have as of 2025?
92. How much storage was added in 2024 and 2025?
93. Which utility has the most storage capacity?
94. How does storage capacity compare between PG&E, SCE, and SDG&E TAC areas?
95. How much of California's storage is utility-scale versus distributed?

## Generation Infrastructure

96. What is California's total operating generation capacity?
97. What percentage of California's generation is from oil/gas?
98. Which county has the most generation capacity?
99. What is Diablo Canyon's capacity and when did it start operating?
100. How much generation is under construction or pre-construction?

## Capacity Adequacy

101. What is the capacity margin at 2040 under CEC Local Reliability?
102. Does SCE's TAC area face a deficit under ClimateFEAT projections, and when?
103. How do imports affect the capacity adequacy picture?
104. Why is storage duration a critical caveat for capacity adequacy?
105. How are split counties like Sacramento allocated between PG&E and SMUD?