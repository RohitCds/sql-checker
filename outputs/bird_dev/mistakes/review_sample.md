# Check Claude's mistake tags

30 of the 219 tagged wrong queries, picked at random (seed 0): 12 has rows, defensible, 12 has rows, not defensible, 3 no rows, 3 fails to run.
For each, read the question, the query and the reference, then fill in the three lines at the end.
The kinds of mistake are explained in README.md in this folder. "Defensible" means a careful person
could accept the query as answering the question, even though BIRD counts it wrong.

## 1. gemma3_12b-753 (no rows, superhero)

**Question:** Among the superheroes with height from 170 to 190, list the names of the superheroes with no eye color.  
**Hint:** height from 170 to 190 refers to height_cm BETWEEN 170 AND 190; no eye color refers to colour = 'No Colour'

**Query**
```sql
SELECT
  superhero_name
FROM superhero
WHERE
  height_cm BETWEEN 170 AND 190 AND eye_colour_id IS NULL
```
**Its output**
```
Columns: superhero_name
The query returned no rows.
```
**BIRD's reference**
```sql
SELECT DISTINCT T1.superhero_name FROM superhero AS T1 INNER JOIN colour AS T2 ON T1.eye_colour_id = T2.id WHERE T1.height_cm BETWEEN 170 AND 190 AND T2.colour = 'No Colour'
```
**Reference output**
```
Columns: superhero_name
15 rows:
Chuck Norris
Destroyer
Flash III
Goku
Green Goblin III
Indiana Jones
Judge Dredd
Mister Freeze
... and 7 more rows
```

**Claude's tag:** `wrong_source`; not defensible  
**Claude's note:** treats 'no eye colour' as NULL instead of the 'No Colour' colour

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:

## 2. gemma3_12b-728 (has rows, superhero)

**Question:** Rank superheroes from Marvel Comics by their eye color popularity, starting with the most common color.  
**Hint:** the superheroes from Marvel Comics refers to publisher_name = 'Marvel Comics'; most common color refers to COUNT(superhero.id) DESC;

**Query**
```sql
SELECT
  c.colour,
  COUNT(s.id) AS superhero_count
FROM superhero AS s
JOIN colour AS c
  ON s.eye_colour_id = c.id
JOIN publisher AS p
  ON s.publisher_id = p.id
WHERE
  p.publisher_name = 'Marvel Comics'
GROUP BY
  c.colour
ORDER BY
  superhero_count DESC
```
**Its output**
```
Columns: colour | superhero_count
19 rows:
Blue | 126
Brown | 89
No Colour | 47
Green | 40
Red | 31
Yellow | 13
White | 12
Black | 11
... and 11 more rows
```
**BIRD's reference**
```sql
SELECT colour.colour AS EyeColor, COUNT(superhero.id) AS Count, RANK() OVER (ORDER BY COUNT(superhero.id) DESC) AS PopularityRank FROM superhero INNER JOIN colour ON superhero.eye_colour_id = colour.id INNER JOIN publisher ON superhero.publisher_id = publisher.id WHERE publisher.publisher_name = 'Marvel Comics' GROUP BY colour.colour
```
**Reference output**
```
Columns: EyeColor | Count | PopularityRank
19 rows:
Blue | 126 | 1
Brown | 89 | 2
No Colour | 47 | 3
Green | 40 | 4
Red | 31 | 5
Yellow | 13 | 6
White | 12 | 7
Black | 11 | 8
... and 11 more rows
```

**Claude's tag:** `output_shape`; defensible  
**Claude's note:** right counts and order; the reference adds a rank column

- Agree with the tag? (yes / no):
- Agree it is defensible? (yes / no):
- Comment:

## 3. gemma3_12b-1399 (has rows, student_club)

**Question:** Did Maya Mclean attend the 'Women's Soccer' event?  
**Hint:** Maya Mclean is the full name; full name refers to first_name, last_name; 'Women's Soccer' is an event_name

**Query**
```sql
SELECT
  T1.link_to_member
FROM attendance AS T1
INNER JOIN member AS T2
  ON T1.link_to_member = T2.member_id
INNER JOIN event AS T3
  ON T1.link_to_event = T3.event_id
WHERE
  T2.first_name = 'Maya' AND T2.last_name = 'Mclean' AND T3.event_name = 'Women''s Soccer'
```
**Its output**
```
Columns: link_to_member
1 row:
recZ4PkGERzl9ziHO
```
**BIRD's reference**
```sql
SELECT CASE WHEN T3.event_name = 'Women''s Soccer' THEN 'YES' END AS result FROM member AS T1 INNER JOIN attendance AS T2 ON T1.member_id = T2.link_to_member INNER JOIN event AS T3 ON T2.link_to_event = T3.event_id WHERE T1.first_name = 'Maya' AND T1.last_name = 'Mclean'
```
**Reference output**
```
Columns: result
14 rows:
YES
NULL
NULL
NULL
NULL
NULL
NULL
NULL
... and 6 more rows
```

**Claude's tag:** `output_shape`; defensible  
**Claude's note:** returns a row (the member id) when she attended, which answers yes; the reference returns YES/NULL for each of her events

- Agree with the tag? (yes / no):
- Agree it is defensible? (yes / no):
- Comment:

## 4. qwen_coder_14b-1406 (has rows, student_club)

**Question:** Among the budgets for Food, which one has the highest budgeted amount?  
**Hint:** MAX(amount) where category = 'Food'

**Query**
```sql
SELECT budget_id, amount 
FROM budget 
WHERE category = 'Food' 
ORDER BY amount DESC 
LIMIT 1
```
**Its output**
```
Columns: budget_id | amount
1 row:
recca5tkvdQgoLKZz | 350
```
**BIRD's reference**
```sql
SELECT budget_id FROM budget WHERE category = 'Food' AND amount = ( SELECT MAX(amount) FROM budget )
```
**Reference output**
```
Columns: budget_id
1 row:
recca5tkvdQgoLKZz
```

**Claude's tag:** `output_shape`; defensible  
**Claude's note:** right budget with an extra amount column

- Agree with the tag? (yes / no):
- Agree it is defensible? (yes / no):
- Comment:

## 5. gemma3_12b-1377 (has rows, student_club)

**Question:** How many student have the position of president?  
**Hint:** 'President' is a position of Student Club

**Query**
```sql
SELECT
  COUNT(member_id)
FROM member
WHERE
  position = 'president'
```
**Its output**
```
Columns: COUNT(member_id)
1 row:
0
```
**BIRD's reference**
```sql
SELECT COUNT(member_id) FROM member WHERE position = 'President'
```
**Reference output**
```
Columns: COUNT(member_id)
1 row:
1
```

**Claude's tag:** `wrong_literal`; not defensible  
**Claude's note:** 'president' but the stored value is 'President'

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:

## 6. qwen_coder_14b-1350 (no rows, student_club)

**Question:** What is the status of the event which bought "Post Cards, Posters" on 2019/8/20?  
**Hint:** 'Post Cards, Posters' is an expense description; on 2019/8/20 refers to expense_date = '2019-8-20'; status of event refers to event_status

**Query**
```sql
SELECT T2.event_status 
FROM expense AS T1 
INNER JOIN budget AS T2 
ON T1.link_to_budget = T2.budget_id 
WHERE T1.expense_description = 'Post Cards, Posters' AND T1.expense_date = '2019-8-20'
```
**Its output**
```
Columns: event_status
The query returned no rows.
```
**BIRD's reference**
```sql
SELECT T1.event_status FROM budget AS T1 INNER JOIN expense AS T2 ON T1.budget_id = T2.link_to_budget WHERE T2.expense_description = 'Post Cards, Posters' AND T2.expense_date = '2019-08-20'
```
**Reference output**
```
Columns: event_status
1 row:
Closed
```

**Claude's tag:** `wrong_literal`; not defensible  
**Claude's note:** '2019-8-20' as the hint says, but the stored value is '2019-08-20' (misleading hint)

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:

## 7. qwen_coder_14b-1389 (fails to run, student_club)

**Question:** Which event has the lowest cost?  
**Hint:** event refers to event_name; lowest cost means MIN(cost)

**Query**
```sql
SELECT e.event_name
FROM event e
JOIN expense ex ON e.event_id = ex.link_to_event
GROUP BY e.event_name
ORDER BY SUM(ex.cost) ASC
LIMIT 1
```
**Its output**
```
The query failed with this SQLite error: no such column: ex.link_to_event
```
**BIRD's reference**
```sql
SELECT T1.event_name FROM event AS T1 INNER JOIN budget AS T2 ON T1.event_id = T2.link_to_event INNER JOIN expense AS T3 ON T2.budget_id = T3.link_to_budget ORDER BY T3.cost LIMIT 1
```
**Accepted alternative**
```sql
SELECT T1.event_name FROM event AS T1 INNER JOIN budget AS T2 ON T1.event_id = T2.link_to_event INNER JOIN expense AS T3 ON T2.budget_id = T3.link_to_budget WHERE T3.cost = (SELECT MIN(T6.cost) FROM event AS T4 INNER JOIN budget AS T5 ON T4.event_id = T5.link_to_event INNER JOIN expense AS T6 ON T5.budget_id = T6.link_to_budget)
```
**Reference output**
```
Columns: event_name
1 row:
November Speaker
```

**Claude's tag:** `schema_error`; not defensible  
**Claude's note:** expense has no link_to_event; it links through budget

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:

## 8. qwen_coder_14b-1433 (has rows, student_club)

**Question:** Which countries have zip codes with post office boxes?  
**Hint:** zip codes that have post office boxes refers to type = 'PO Box'

**Query**
```sql
SELECT DISTINCT county 
FROM zip_code 
WHERE type = 'PO Box'
```
**Its output**
```
Columns: county
1425 rows:
NULL
Lares Municipio
Vega Baja Municipio
Culebra Municipio
Aibonito Municipio
San Juan Municipio
San Juan
Dorado Municipio
... and 1417 more rows
```
**BIRD's reference**
```sql
SELECT DISTINCT county FROM zip_code WHERE type = 'PO Box' AND county IS NOT NULL
```
**Reference output**
```
Columns: county
1424 rows:
Lares Municipio
Vega Baja Municipio
Culebra Municipio
Aibonito Municipio
San Juan Municipio
San Juan
Dorado Municipio
Toa Baja Municipio
... and 1416 more rows
```

**Claude's tag:** `filter_missing`; defensible  
**Claude's note:** same counties plus one NULL row; the reference drops NULL

- Agree with the tag? (yes / no):
- Agree it is defensible? (yes / no):
- Comment:

## 9. qwen_coder_14b-1366 (has rows, student_club)

**Question:** List all the members who attended the event "October Meeting".  
**Hint:** 'October Meeting' is an event name;

**Query**
```sql
SELECT T1.first_name, T1.last_name
FROM member AS T1
INNER JOIN attendance AS T2 ON T1.member_id = T2.link_to_member
INNER JOIN event AS T3 ON T2.link_to_event = T3.event_id
WHERE T3.event_name = 'October Meeting'
```
**Its output**
```
Columns: first_name | last_name
23 rows:
Phillip | Cullen
Katy | Balentine
Matthew | Snay
Luisa | Guidi
Garrett | Gerke
Maya | Mclean
Edwardo | Ing
Emily | Jaquith
... and 15 more rows
```
**BIRD's reference**
```sql
SELECT DISTINCT T3.member_id FROM event AS T1 INNER JOIN attendance AS T2 ON T1.event_id = T2.link_to_event INNER JOIN member AS T3 ON T2.link_to_member = T3.member_id WHERE T1.event_name = 'October Meeting'
```
**Reference output**
```
Columns: member_id
23 rows:
recD078PnS3x2doBe
recP6DJPyi5donvXL
recEFd8s6pkrTt4Pz
rec28ORZgcm1dtqBZ
recf4UKTfipCzgcSA
recZ4PkGERzl9ziHO
recTjHY5xXhvkCdVT
recT92PyyZCGq1R68
... and 15 more rows
```

**Claude's tag:** `output_shape`; defensible  
**Claude's note:** lists members by name; the reference lists member ids

- Agree with the tag? (yes / no):
- Agree it is defensible? (yes / no):
- Comment:

## 10. gemma3_12b-786 (has rows, superhero)

**Question:** How many heroes have the highest attribute value in strength?  
**Hint:** highest attribute value in strength refers to MAX(attribute_value) WHERE attribute_name = 'Strength';

**Query**
```sql
SELECT
  COUNT(T1.hero_id)
FROM hero_attribute AS T1
INNER JOIN (
  SELECT
    MAX(attribute_value) AS max_attribute_value
  FROM hero_attribute
  WHERE
    attribute_id = (
      SELECT
        id
      FROM attribute
      WHERE
        attribute_name = 'Strength'
    )
) AS T2
ON T1.attribute_value = T2.max_attribute_value
```
**Its output**
```
Columns: COUNT(T1.hero_id)
1 row:
279
```
**BIRD's reference**
```sql
SELECT COUNT(T1.hero_id) FROM hero_attribute AS T1 INNER JOIN attribute AS T2 ON T1.attribute_id = T2.id WHERE T2.attribute_name = 'Strength' AND T1.attribute_value = ( SELECT MAX(attribute_value) FROM hero_attribute )
```
**Reference output**
```
Columns: COUNT(T1.hero_id)
1 row:
63
```

**Claude's tag:** `filter_missing`; not defensible  
**Claude's note:** matches the top strength value against every attribute, not only Strength

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:

## 11. qwen_coder_14b-1441 (has rows, student_club)

**Question:** How many members have education major in the College of Education & Human Services?  
**Hint:** 'education' is the major name; 'Member' is a position of club;

**Query**
```sql
SELECT COUNT(T1.member_id) 
FROM member AS T1 
INNER JOIN major AS T2 
ON T1.link_to_major = T2.major_id 
WHERE T2.college = 'College of Education & Human Services' 
AND T1.position = 'Member'
```
**Its output**
```
Columns: COUNT(T1.member_id)
1 row:
5
```
**BIRD's reference**
```sql
SELECT COUNT(T1.member_id) FROM member AS T1 INNER JOIN major AS T2 ON T2.major_id = T1.link_to_major WHERE T1.position = 'Member' AND T2.major_name LIKE '%Education%' AND T2.college = 'College of Education & Human Services'
```
**Reference output**
```
Columns: COUNT(T1.member_id)
1 row:
2
```

**Claude's tag:** `filter_missing`; not defensible  
**Claude's note:** no filter on the Education major, so counts every major in the college

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:

## 12. gemma3_12b-1390 (fails to run, student_club)

**Question:** Based on the total cost for all event, what is the percentage of cost for Yearly Kickoff event?  
**Hint:** percentage = DIVIDE(SUM(cost where event_name = 'Yearly Kickoff'), SUM(cost)) * 100

**Query**
```sql
SELECT
  CAST(SUM(CASE WHEN T1.event_name = 'Yearly Kickoff' THEN T1.cost ELSE 0 END) AS REAL) * 100 / SUM(T1.cost)
FROM event AS T1
INNER JOIN budget AS T2
  ON T1.event_id = T2.link_to_event
INNER JOIN expense AS T3
  ON T2.budget_id = T3.link_to_budget
```
**Its output**
```
The query failed with this SQLite error: no such column: T1.cost
```
**BIRD's reference**
```sql
SELECT CAST(SUM(CASE WHEN T1.event_name = 'Yearly Kickoff' THEN T3.cost ELSE 0 END) AS REAL) * 100 / SUM(T3.cost) FROM event AS T1 INNER JOIN budget AS T2 ON T1.event_id = T2.link_to_event INNER JOIN expense AS T3 ON T2.budget_id = T3.link_to_budget
```
**Reference output**
```
Columns: CAST(SUM(CASE WHEN T1.event_name = 'Yearly Kickoff' THEN T3.cost ELSE 0 END) AS REAL) * 100 / SUM(T3.cost)
1 row:
21.530164665276477
```

**Claude's tag:** `schema_error`; not defensible  
**Claude's note:** cost is in expense, not event

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:

## 13. gemma3_12b-1359 (has rows, student_club)

**Question:** How many times was the budget in Advertisement for "Yearly Kickoff" meeting more than "October Meeting"?  
**Hint:** budget in Advertisement refer to category = 'Advertisement' in the budget table; DIVIDE(SUM(amount when event_name = 'Yearly Kickoff'), SUM(amount when event_name = 'October Meeting'))

**Query**
```sql
SELECT
  SUM(CASE WHEN T1.event_name = 'Yearly Kickoff' THEN T2.amount ELSE 0 END) / SUM(CASE WHEN T1.event_name = 'October Meeting' THEN T2.amount ELSE 0 END)
FROM event AS T1
INNER JOIN budget AS T2
  ON T1.event_id = T2.link_to_event
WHERE
  T2.category = 'Advertisement'
```
**Its output**
```
Columns: SUM(CASE WHEN T1.event_name = 'Yearly Kickoff' THEN T2.amount ELSE 0 END) / SUM(CASE WHEN T1.event_name = 'October Meeting' THEN T2.amount ELSE 0 END)
1 row:
2
```
**BIRD's reference**
```sql
SELECT CAST(SUM(CASE WHEN T2.event_name = 'Yearly Kickoff' THEN T1.amount ELSE 0 END) AS REAL) / SUM(CASE WHEN T2.event_name = 'October Meeting' THEN T1.amount ELSE 0 END) FROM budget AS T1 INNER JOIN event AS T2 ON T1.link_to_event = T2.event_id WHERE T1.category = 'Advertisement' AND T2.type = 'Meeting'
```
**Reference output**
```
Columns: CAST(SUM(CASE WHEN T2.event_name = 'Yearly Kickoff' THEN T1.amount ELSE 0 END) AS REAL) / SUM(CASE WHEN T2.event_name = 'October Meeting' THEN T1.amount ELSE 0 END)
1 row:
2.727272727272727
```

**Claude's tag:** `calculation`; not defensible  
**Claude's note:** integer division gives 2 instead of 2.73

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:

## 14. gemma3_12b-732 (fails to run, superhero)

**Question:** Which publisher published the slowest superhero?  
**Hint:** the slowest superhero refers to attribute_name = 'Speed' where MIN(attribute_value); publisher refers to publisher_name

**Query**
```sql
SELECT
  T1.publisher_name
FROM publisher AS T1
INNER JOIN superhero AS T2
  ON T1.id = T2.publisher_id
INNER JOIN hero_attribute AS T3
  ON T2.id = T3.hero_id
WHERE
  T3.attribute_name = 'Speed'
ORDER BY
  T3.attribute_value
LIMIT 1
```
**Its output**
```
The query failed with this SQLite error: no such column: T3.attribute_name
```
**BIRD's reference**
```sql
SELECT T2.publisher_name FROM superhero AS T1 INNER JOIN publisher AS T2 ON T1.publisher_id = T2.id INNER JOIN hero_attribute AS T3 ON T1.id = T3.hero_id INNER JOIN attribute AS T4 ON T3.attribute_id = T4.id WHERE T4.attribute_name = 'Speed' ORDER BY T3.attribute_value LIMIT 1
```
**Reference output**
```
Columns: publisher_name
1 row:
Marvel Comics
```

**Claude's tag:** `schema_error`; not defensible  
**Claude's note:** attribute_name is in attribute, not hero_attribute

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:

## 15. qwen_coder_14b-1496 (has rows, debit_card_specializing)

**Question:** Which client segment consumed the least in September 2013?  
**Hint:** September 2013 refers to yearmonth.date = '201309'

**Query**
```sql
SELECT c.Segment
FROM customers c
JOIN yearmonth y ON c.CustomerID = y.CustomerID
WHERE y.Date = '201309'
GROUP BY c.Segment
ORDER BY SUM(y.Consumption) ASC
LIMIT 1
```
**Its output**
```
Columns: Segment
1 row:
LAM
```
**BIRD's reference**
```sql
SELECT T1.Segment FROM customers AS T1 INNER JOIN yearmonth AS T2 ON T1.CustomerID = T2.CustomerID WHERE T2.Date = '201309' GROUP BY T1.CustomerID ORDER BY SUM(T2.Consumption) ASC LIMIT 1
```
**Reference output**
```
Columns: Segment
1 row:
KAM
```

**Claude's tag:** `reference_issue`; defensible  
**Claude's note:** groups by segment, a natural reading; the reference groups by customer and returns that customer's segment

- Agree with the tag? (yes / no):
- Agree it is defensible? (yes / no):
- Comment:

## 16. gemma3_12b-1531 (has rows, debit_card_specializing)

**Question:** Who is the top spending customer and how much is the average price per single item purchased by this customer? What currency was being used?  
**Hint:** average price per single item = Total(price) / Total(amount)

**Query**
```sql
SELECT
  C.CustomerID,
  SUM(T.Price * T.Amount) AS TotalSpent,
  AVG(T.Price) AS AvgPricePerItem,
  C.Currency
FROM transactions_1k AS T
JOIN customers AS C
  ON T.CustomerID = C.CustomerID
GROUP BY
  C.CustomerID
ORDER BY
  TotalSpent DESC
LIMIT 1
```
**Its output**
```
Columns: CustomerID | TotalSpent | AvgPricePerItem | Currency
1 row:
13665 | 1521297.3599999999 | 5762.49 | CZK
```
**BIRD's reference**
```sql
SELECT T2.CustomerID, SUM(T2.Price / T2.Amount), T1.Currency FROM customers AS T1 INNER JOIN transactions_1k AS T2 ON T1.CustomerID = T2.CustomerID WHERE T2.CustomerID = ( SELECT CustomerID FROM yearmonth ORDER BY Consumption DESC LIMIT 1 ) GROUP BY T2.CustomerID, T1.Currency
```
**Reference output**
```
Columns: CustomerID | SUM(T2.Price / T2.Amount) | Currency
1 row:
12459 | 203.8560787354258 | CZK
```

**Claude's tag:** `calculation` (also output_shape); not defensible  
**Claude's note:** AVG(Price) instead of total price / total amount; Price * Amount for spending; extra column

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:

## 17. qwen_coder_14b-1370 (has rows, student_club)

**Question:** List all the expenses incurred by the vice president.  
**Hint:** expense refers to expense_description; 'Vice President' is a position of the Student Club

**Query**
```sql
SELECT T1.expense_description
FROM expense AS T1
INNER JOIN member AS T2 ON T1.link_to_member = T2.member_id
WHERE T2.position = 'Vice President'
```
**Its output**
```
Columns: expense_description
11 rows:
Pizza
Pizza
Pizza
Posters
Posters
Water, chips, cookies
Posters
Water, chips, cookies
... and 3 more rows
```
**BIRD's reference**
```sql
SELECT T2.expense_id, T2.expense_description FROM member AS T1 INNER JOIN expense AS T2 ON T1.member_id = T2.link_to_member WHERE T1.position = 'Vice President'
```
**Reference output**
```
Columns: expense_id | expense_description
11 rows:
rec1oMgNFt7Y0G40x | Pizza
recHPdtBtpThSA9lq | Pizza
recILV3eykJuWc489 | Pizza
recIudsuLiDpzK8Io | Posters
recJnyr7Z1CjAlHgA | Posters
recTUt9QxJ0Sp3H3m | Water, chips, cookies
recc708ab2lufAlNR | Posters
reccb1HM5bxQG3mLF | Water, chips, cookies
... and 3 more rows
```

**Claude's tag:** `output_shape`; defensible  
**Claude's note:** same expenses; the reference adds expense_id

- Agree with the tag? (yes / no):
- Agree it is defensible? (yes / no):
- Comment:

## 18. qwen_coder_14b-1325 (has rows, student_club)

**Question:** What is the most expensive item that was spent in support of club events?  
**Hint:** item in support of club events refers to expense_description; most expensive refers to MAX(cost)

**Query**
```sql
SELECT expense_description, MAX(cost) AS max_cost
FROM expense
ORDER BY cost DESC
LIMIT 1
```
**Its output**
```
Columns: expense_description | max_cost
1 row:
Club shirts | 295.12
```
**BIRD's reference**
```sql
SELECT expense_description FROM expense ORDER BY cost DESC LIMIT 1
```
**Reference output**
```
Columns: expense_description
1 row:
Club shirts
```

**Claude's tag:** `output_shape`; defensible  
**Claude's note:** right item with an extra cost column

- Agree with the tag? (yes / no):
- Agree it is defensible? (yes / no):
- Comment:

## 19. qwen_coder_14b-1524 (no rows, debit_card_specializing)

**Question:** What's the nationality of the customer who spent 548.4 in 2012/8/24?  
**Hint:** '2012/8/24' can be represented by '2012-08-24'

**Query**
```sql
SELECT T2.Currency
FROM transactions_1k AS T1
INNER JOIN customers AS T2 ON T1.CustomerID = T2.CustomerID
WHERE T1.Date = '2012-08-24' AND T1.Amount = 548.4
```
**Its output**
```
Columns: Currency
The query returned no rows.
```
**BIRD's reference**
```sql
SELECT T2.Country FROM transactions_1k AS T1 INNER JOIN gasstations AS T2 ON T1.GasStationID = T2.GasStationID WHERE T1.Date = '2012-08-24' AND T1.Price = 548.4
```
**Reference output**
```
Columns: Country
1 row:
CZE
```

**Claude's tag:** `wrong_source`; not defensible  
**Claude's note:** returns currency as nationality; matches Amount instead of Price

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:

## 20. qwen_coder_14b-805 (has rows, superhero)

**Question:** List the full names of superheroes with missing weight.  
**Hint:** missing weight refers to weight_kg = 0 OR weight_kg = NULL;

**Query**
```sql
SELECT full_name FROM superhero WHERE weight_kg IS NULL OR weight_kg = 0
```
**Its output**
```
Columns: full_name
236 rows:
Abraxas
-
Alexander J. Mercer
Alex Woolsly
NULL
Ando Masahashi
Liam
-
... and 228 more rows
```
**BIRD's reference**
```sql
SELECT DISTINCT full_name FROM superhero WHERE full_name IS NOT NULL AND (weight_kg IS NULL OR weight_kg = 0)
```
**Reference output**
```
Columns: full_name
107 rows:
Abraxas
-
Alexander J. Mercer
Alex Woolsly
Ando Masahashi
Liam
Jason Wynn
Arthur Curry, Jr.
... and 99 more rows
```

**Claude's tag:** `filter_missing`; defensible  
**Claude's note:** same names plus one NULL row; the reference drops NULL

- Agree with the tag? (yes / no):
- Agree it is defensible? (yes / no):
- Comment:

## 21. gemma3_12b-791 (has rows, superhero)

**Question:** Calculate the average height for each superhero.  
**Hint:** average = DIVIDE(SUM(height_cm), COUNT(all heros));

**Query**
```sql
SELECT
  AVG(height_cm)
FROM superhero
```
**Its output**
```
Columns: AVG(height_cm)
1 row:
267.7514450867052
```
**BIRD's reference**
```sql
SELECT CAST(SUM(height_cm) AS REAL) / COUNT(id) FROM superhero
```
**Reference output**
```
Columns: CAST(SUM(height_cm) AS REAL) / COUNT(id)
1 row:
247.04533333333333
```

**Claude's tag:** `reference_issue`; defensible  
**Claude's note:** AVG skips heroes with no height; the reference divides by all heroes, as its hint says

- Agree with the tag? (yes / no):
- Agree it is defensible? (yes / no):
- Comment:

## 22. qwen_coder_14b-786 (has rows, superhero)

**Question:** How many heroes have the highest attribute value in strength?  
**Hint:** highest attribute value in strength refers to MAX(attribute_value) WHERE attribute_name = 'Strength';

**Query**
```sql
SELECT COUNT(*) AS num_heroes
FROM (
    SELECT hero_id
    FROM attribute
    INNER JOIN hero_attribute ON attribute.id = hero_attribute.attribute_id
    WHERE attribute.attribute_name = 'Strength'
    GROUP BY hero_id
    HAVING MAX(hero_attribute.attribute_value)
) AS max_strength_heroes
```
**Its output**
```
Columns: num_heroes
1 row:
623
```
**BIRD's reference**
```sql
SELECT COUNT(T1.hero_id) FROM hero_attribute AS T1 INNER JOIN attribute AS T2 ON T1.attribute_id = T2.id WHERE T2.attribute_name = 'Strength' AND T1.attribute_value = ( SELECT MAX(attribute_value) FROM hero_attribute )
```
**Reference output**
```
Columns: COUNT(T1.hero_id)
1 row:
63
```

**Claude's tag:** `filter_wrong`; not defensible  
**Claude's note:** HAVING MAX(value) is always true, so it counts every hero with a strength value

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:

## 23. gemma3_12b-1492 (has rows, debit_card_specializing)

**Question:** What percentage of KAM customers pay in euros?  
**Hint:** Percentage of KAM uses Euro = (Total of KAM uses Euro / Total of KAM) * 100%.

**Query**
```sql
SELECT
  CAST(SUM(CASE WHEN T1.Currency = 'EUR' THEN 1 ELSE 0 END) AS REAL) * 100 / COUNT(T1.CustomerID)
FROM customers AS T1
INNER JOIN transactions_1k AS T2
  ON T1.CustomerID = T2.CustomerID
WHERE
  T1.Segment = 'KAM'
```
**Its output**
```
Columns: CAST(SUM(CASE WHEN T1.Currency = 'EUR' THEN 1 ELSE 0 END) AS REAL) * 100 / COUNT(T1.CustomerID)
1 row:
2.004008016032064
```
**BIRD's reference**
```sql
SELECT CAST(SUM(Currency = 'EUR') AS FLOAT) * 100 / COUNT(CustomerID) FROM customers WHERE Segment = 'KAM'
```
**Reference output**
```
Columns: CAST(SUM(Currency = 'EUR') AS FLOAT) * 100 / COUNT(CustomerID)
1 row:
3.480392156862745
```

**Claude's tag:** `join`; not defensible  
**Claude's note:** joining transactions counts transactions, not customers

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:

## 24. gemma3_12b-801 (has rows, superhero)

**Question:** Find the ratio between male superheroes and female superheroes.  
**Hint:** ratio = DIVIDE(SUM(gender_id = 1) / SUM(gender_id = 2)); male superheroes refers to gender = 'Female'; female superheroes refers to gender = 'Male';

**Query**
```sql
SELECT
  CAST(SUM(CASE WHEN T1.gender = 'Female' THEN 1 ELSE 0 END) AS REAL) / SUM(CASE WHEN T1.gender = 'Male' THEN 1 ELSE 0 END)
FROM gender AS T1
INNER JOIN superhero AS T2
  ON T1.id = T2.gender_id
```
**Its output**
```
Columns: CAST(SUM(CASE WHEN T1.gender = 'Female' THEN 1 ELSE 0 END) AS REAL) / SUM(CASE WHEN T1.gender = 'Male' THEN 1 ELSE 0 END)
1 row:
0.3911368015414258
```
**BIRD's reference**
```sql
SELECT CAST(COUNT(CASE WHEN T2.gender = 'Male' THEN T1.id ELSE NULL END) AS REAL) / COUNT(CASE WHEN T2.gender = 'Female' THEN T1.id ELSE NULL END) FROM superhero AS T1 INNER JOIN gender AS T2 ON T1.gender_id = T2.id
```
**Reference output**
```
Columns: CAST(COUNT(CASE WHEN T2.gender = 'Male' THEN T1.id ELSE NULL END) AS REAL) / COUNT(CASE WHEN T2.gender = 'Female' THEN T1.id ELSE NULL END)
1 row:
2.5566502463054186
```

**Claude's tag:** `calculation`; not defensible  
**Claude's note:** female / male instead of male / female, misled by a hint that swaps the two

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:

## 25. gemma3_12b-1472 (has rows, debit_card_specializing)

**Question:** In 2012, who had the least consumption in LAM?  
**Hint:** Year 2012 can be presented as Between 201201 And 201212; The first 4 strings of the Date values in the yearmonth table can represent year.

**Query**
```sql
SELECT
  CustomerID
FROM yearmonth
WHERE
  Date BETWEEN '201201' AND '201212'
ORDER BY
  Consumption
LIMIT 1
```
**Its output**
```
Columns: CustomerID
1 row:
39228
```
**BIRD's reference**
```sql
SELECT T1.CustomerID FROM customers AS T1 INNER JOIN yearmonth AS T2 ON T1.CustomerID = T2.CustomerID WHERE T1.Segment = 'LAM' AND SUBSTR(T2.Date, 1, 4) = '2012' GROUP BY T1.CustomerID ORDER BY SUM(T2.Consumption) ASC LIMIT 1
```
**Reference output**
```
Columns: CustomerID
1 row:
47273
```

**Claude's tag:** `filter_missing` (also aggregation); not defensible  
**Claude's note:** no LAM segment filter; takes one month's row instead of the customer's 2012 total

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:

## 26. qwen_coder_14b-1427 (has rows, student_club)

**Question:** What are the budget category of the events located at MU 215 and a guest speaker type with a 0 budget spent?  
**Hint:** budget category refers to category; events located at refers to location; type = 'Guest Speaker'; 0 budget spent refers to spent = 0; 

**Query**
```sql
SELECT DISTINCT T2.category
FROM event AS T1
INNER JOIN budget AS T2 ON T1.event_id = T2.link_to_event
WHERE T1.location = 'MU 215'
  AND T1.type = 'Guest Speaker'
  AND T2.spent = 0
```
**Its output**
```
Columns: category
4 rows:
Speaker Gifts
Food
Parking
Advertisement
```
**BIRD's reference**
```sql
SELECT DISTINCT T2.category, T1.type FROM event AS T1 INNER JOIN budget AS T2 ON T1.event_id = T2.link_to_event WHERE T1.location = 'MU 215' AND T2.spent = 0 AND T1.type = 'Guest Speaker'
```
**Reference output**
```
Columns: category | type
4 rows:
Speaker Gifts | Guest Speaker
Food | Guest Speaker
Parking | Guest Speaker
Advertisement | Guest Speaker
```

**Claude's tag:** `output_shape`; defensible  
**Claude's note:** right categories; the reference adds the type column

- Agree with the tag? (yes / no):
- Agree it is defensible? (yes / no):
- Comment:

## 27. gemma3_12b-1498 (has rows, debit_card_specializing)

**Question:** What is the highest monthly consumption in the year 2012?  
**Hint:** The first 4 strings of the Date values in the yearmonth table can represent year; The 5th and 6th string of the date can refer to month.

**Query**
```sql
SELECT
  MAX(Consumption)
FROM yearmonth
WHERE
  SUBSTR(Date, 1, 4) = '2012'
```
**Its output**
```
Columns: MAX(Consumption)
1 row:
445279.69
```
**BIRD's reference**
```sql
SELECT SUM(Consumption) FROM yearmonth WHERE SUBSTR(Date, 1, 4) = '2012' GROUP BY SUBSTR(Date, 5, 2) ORDER BY SUM(Consumption) DESC LIMIT 1
```
**Reference output**
```
Columns: SUM(Consumption)
1 row:
51787161.74
```

**Claude's tag:** `aggregation`; not defensible  
**Claude's note:** largest single customer-month instead of the largest monthly total (hint points to grouping by month)

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:

## 28. gemma3_12b-1494 (has rows, debit_card_specializing)

**Question:** What percentage of Slovakian gas stations are premium?  
**Hint:** Percentage of premium gas station = (Total of premium gas station in Slovakia / Total of gas station in Slovakia) * 100%.

**Query**
```sql
SELECT
  CAST(SUM(CASE WHEN T1.Segment = 'Premium' THEN 1 ELSE 0 END) AS REAL) * 100 / SUM(CASE WHEN T1.Country = 'Slovakia' THEN 1 ELSE 0 END)
FROM gasstations AS T1
```
**Its output**
```
Columns: CAST(SUM(CASE WHEN T1.Segment = 'Premium' THEN 1 ELSE 0 END) AS REAL) * 100 / SUM(CASE WHEN T1.Country = 'Slovakia' THEN 1 ELSE 0 END)
1 row:
NULL
```
**BIRD's reference**
```sql
SELECT CAST(SUM(IIF(Segment = 'Premium', 1, 0)) AS FLOAT) * 100 / COUNT(GasStationID) FROM gasstations WHERE Country = 'SVK'
```
**Reference output**
```
Columns: CAST(SUM(IIF(Segment = 'Premium', 1, 0)) AS FLOAT) * 100 / COUNT(GasStationID)
1 row:
35.68181818181818
```

**Claude's tag:** `wrong_literal` (also filter_wrong); not defensible  
**Claude's note:** 'Slovakia' but the stored value is 'SVK'; numerator not limited to Slovakia

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:

## 29. gemma3_12b-837 (has rows, superhero)

**Question:** Give the hero ID of superhero with the lowest attribute value.  
**Hint:** lowest attribute value refers to MIN(attribute_value);

**Query**
```sql
SELECT
  T1.hero_id
FROM hero_attribute AS T1
ORDER BY
  T1.attribute_value
LIMIT 1
```
**Its output**
```
Columns: hero_id
1 row:
283
```
**BIRD's reference**
```sql
SELECT hero_id FROM hero_attribute WHERE attribute_value = ( SELECT MIN(attribute_value) FROM hero_attribute )
```
**Reference output**
```
Columns: hero_id
10 rows:
283
397
416
508
558
586
276
276
... and 2 more rows
```

**Claude's tag:** `ordering_limit`; defensible  
**Claude's note:** LIMIT 1 returns one of the heroes tied for the lowest value; the question asks for 'the hero ID'

- Agree with the tag? (yes / no):
- Agree it is defensible? (yes / no):
- Comment:

## 30. qwen_coder_14b-1529 (has rows, debit_card_specializing)

**Question:** What is the amount spent by customer "38508" at the gas stations? How much had the customer spent in January 2012?  
**Hint:** January 2012 refers to the Date value = '201201'

**Query**
```sql
SELECT 
    SUM(Amount) AS TotalAmountSpent,
    SUM(CASE WHEN Date LIKE '2012-01%' THEN Amount ELSE 0 END) AS AmountSpentInJanuary2012
FROM 
    transactions_1k
WHERE 
    CustomerID = 38508
```
**Its output**
```
Columns: TotalAmountSpent | AmountSpentInJanuary2012
1 row:
148 | 0
```
**BIRD's reference**
```sql
SELECT SUM(T1.Price) , SUM(IIF(T3.Date = '201201', T1.Price, 0)) FROM transactions_1k AS T1 INNER JOIN gasstations AS T2 ON T1.GasStationID = T2.GasStationID INNER JOIN yearmonth AS T3 ON T1.CustomerID = T3.CustomerID WHERE T1.CustomerID = '38508'
```
**Reference output**
```
Columns: SUM(T1.Price) | SUM(IIF(T3.Date = '201201', T1.Price, 0))
1 row:
68740.2 | 3437.01
```

**Claude's tag:** `wrong_source`; not defensible  
**Claude's note:** sums Amount (quantity) instead of Price; the reference also inflates its total by joining yearmonth

- Agree with the tag? (yes / no):
- Agree it is not defensible? (yes / no):
- Comment:
