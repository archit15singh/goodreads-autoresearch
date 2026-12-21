# Search validation

Frozen sample, seed 42. The final test is excluded.

|Trial|ROC-AUC|AP|Recall|FPR|AUC on unseen reviewers|AUC without warning words|
|---|---:|---:|---:|---:|---:|---:|
|word-prev|0.7333|0.0912|0.2137|0.0500|0.7318|0.7341|
|word|0.6987|0.0748|0.1641|0.0500|0.6964|0.7001|
|char|0.6929|0.0732|0.1695|0.0498|0.6929|0.6935|
|position|0.6911|0.0587|0.1046|0.0479|0.6956|0.6916|
|prior|0.5000|0.0327|0.0000|0.0000|0.5000|0.5000|

## Split audit

|Split|Sentences|Marked|Works|Quarantined|SHA-256|
|---|---:|---:|---:|---:|---|
|train|50004|1485|2601|6|5e84f6670c9d77a9231721b1cdb2fc37da184039a6ac2317d69baae9d3ce1a38|
|search|80007|2620|1565|3769|ddf864349d6ee90689c32e0323905f01dc0453064f9294d474040b54f117d420|
|confirm|80019|3119|1562|5252|c94e210018a385ec904f668d63c3453f781f8d39f9a443e7f9c5e27ac4feb17e|
|test|80015|2178|1545|5757|a7056b1612ab2a2f15c90f71769e2e45badd355c9d5c5ff46442f0682f4e7121|
