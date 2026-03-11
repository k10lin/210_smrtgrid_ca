# ClimateFEAT RAG — 100 Gold Questions

Questions organized by topic area. Each question should be answerable from the corpus.

---

## ClimateFEAT vs CEC Comparison

1. How does ClimateFEAT handle humidity differently from the CEC forecast?
2. What are the seven comparison axes between ClimateFEAT and the 2024 IEPR?
3. Why can't the CEC's econometric models handle nonstationary climate inputs?
4. How does ClimateFEAT's spatial resolution compare to the CEC's approach?
5. What climate models appear in both the CEC's WRF ensemble and ClimateFEAT's LOCA2 ensemble?
6. How does ClimateFEAT's modeling architecture differ from the CEC's sector-based approach?
7. What is the CEC's climate gap and why does it matter?
8. How does ClimateFEAT position itself relative to the CEC forecast — replacement or complement?
9. What are the limitations of weather station-based spatial resolution?
10. How does the CEC's linear econometric approach compare to ClimateFEAT's transformer?
11. How does ClimateFEAT's ensemble approach compare to the CEC's WRF runs?
12. Why does the CEC use different weather exceedance levels for different planning processes?
13. How does ClimateFEAT capture nonlinear interactions that the CEC models miss?
14. What is the difference between detrended and trend-retained climate projections?
15. How does ClimateFEAT's data center treatment differ from the CEC's additive load block approach?

## CEC Institutional Context

16. What three agencies consume the CEC demand forecast and for what purposes?
17. What is the MOU between the CEC, CPUC, and CAISO?
18. What is the difference between the Planning Forecast and Local Reliability Scenario?
19. What sectors does the CEC model and what approach does each use?
20. What are the key economic and demographic inputs for the 2024 forecast?
21. What is the role of CAISO in California's electricity planning?
22. How does the CPUC use the CEC forecast?
23. What is the Demand Analysis Working Group?
24. What is RFP-25-803 and how does it align with ClimateFEAT?
25. What is the three-agency cascade in California's energy planning?

## CEC 2024 IEPR Methodology

26. What WRF model runs did the CEC use for the 2024 IEPR?
27. What four new WRF model runs became available but were not used?
28. What is the CEC's data center utilization assumption and where does it come from?
29. How does the CEC categorize data center applications by confidence level?
30. What is AAFS and what drives it?
31. What is AATE and how many ZEVs are projected by 2035?
32. How were BTM PV capacity factors revised in the 2024 IEPR?
33. What are the AAEE scenario levels?
34. What planned improvements did the CEC identify for the 2025 IEPR?
35. What are the headline forecast results for 2040 in the 2024 IEPR?
36. How does the CEC handle temperature in its forecast models?
37. What is the CEC's approach to peak weather variants?
38. How much incremental data center load does the Planning Forecast include versus 2023?
39. Why does data center load growth flatten after 2035 in the CEC forecast?
40. What percentage of projected data center load growth by 2040 is in PG&E territory?

## CEC 2025 IEPR

41. What is the CAISO peak demand forecast for 2040 under the planning scenario with known loads?
42. What are known loads and why were they added in the 2025 IEPR?
43. What changed between the 2024 and 2025 IEPR forecasts?
44. How did the 2025 IEPR scenario structure change from 2024?
45. What is the forecast horizon for the 2025 IEPR?
46. How did the data center forecast change from 2024 to 2025?
47. What is the biggest driver of CAISO peak demand through 2045?
48. Did the 2025 IEPR change the climate methodology?
49. What is the Alternative Local Reliability scenario?
50. What new utilities were added to the data center forecast in 2025?
51. How did the known loads methodology change in the December 2025 update?
52. What is the statewide mid case baseline sales projection for 2045?
53. How do known loads affect the peak hour timing?
54. What AATE and AAFS scenario numbers are used in the 2025 Planning forecast?
55. What stakeholder comments were filed on the 2025 IEPR forecast?

## ClimateFEAT Architecture

56. What are the five input streams in the ClimateFEAT transformer?
57. How does cross-attention fusion work in ClimateFEAT?
58. What is the embedding dimension and number of attention heads?
59. What is the cross-attention dimension?
60. How does the Infrastructure stream differ from the other four streams?
61. What is the prediction head architecture?
62. How many parameters does the ClimateFEAT transformer have?
63. What epoch and validation loss did the best model achieve?
64. What is the county embedding dimension?
65. How does ClimateFEAT handle the day of week encoding?

## Features and Engineering

66. What is dpd_k and how is it derived?
67. What rolling aggregate features does ClimateFEAT use?
68. How are population-weighted features computed from URMA data?
69. What is the 2017 baseline feature and why was 2017 chosen?
70. How many raw features does ClimateFEAT use and from how many source categories?
71. What humidity features does ClimateFEAT include?
72. What features go into the heat wave stream?
73. What features go into the rolling temporal stream?
74. What features go into the weather and time stream?
75. How are degree days computed in ClimateFEAT?
76. What data center features does ClimateFEAT use?
77. What EV features does ClimateFEAT use?
78. How are commuting features used in the model?
79. What is the target variable and how is it defined?
80. How many features does the LightGBM v4 model use?

## Model Performance

81. How does the transformer compare to LightGBM on the test set?
82. What are the known limitations and error patterns in ClimateFEAT?
83. How does the model perform during September heat wave events?
84. What is the population-weighted RMSE and how is it calculated?
85. How does error vary by demand level?
86. How does error vary by county population?
87. What is the model's performance on Los Angeles County?
88. How does the model perform by day of week?
89. How does the model perform by temperature regime?
90. What are the worst 20 predictions and what do they have in common?
91. What is the validation vs test distribution check?
92. How does the transformer compare to Google's TimesFM?

## SSP Scenarios

93. How do SSP370 and SSP245 projections compare through 2040?
94. Which CMIP6 models are in the SSP370 ensemble?
95. Which CMIP6 models are in the SSP245 ensemble?
96. What is the LOCA2 downscaling method and what resolution does it produce?
97. Why do the two SSP scenarios converge through 2040?
98. What is the policy implication of scenario convergence?
99. How many ensemble runs does each SSP scenario have?
100. What is the ensemble asymmetry between SSP370 and SSP245?

## Data Pipeline

101. How does the URMA-to-county spatial aggregation pipeline work?
102. What is the difference between area-mean and population-weighted aggregation?
103. How many pipeline stages are there and what does each do?
104. What is URMA and what spatial resolution does it provide?
105. How does LOCA2 CMIP6 processing differ from URMA processing?