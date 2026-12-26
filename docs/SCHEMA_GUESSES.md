# Guesses about the live database

The schema was worked out from the code. Please compare each point with the real database.

| Guess | Why | If it is wrong |
|---|---|---|
| Table names are the defaults (`feedback`, `events`, `daily_occupancy`, ...) | The old code allowed other names by environment variable. The new code does not | Rename the table, or make a view |
| `staff.staff_id`, `events.id`, `promotions.id`, `feedback.id` are whole numbers | Used as `int`; promotions used text in the address | If `promotions.id` is a UUID, change the type in `routes_office.py` |
| `resort_settings.setting_value` is `jsonb` | One default is a list | Convert the column first |
| `promotions.room_types` is `text[]` | Sent as a list | If `jsonb`, it should still work; test it |
| `staff_schedule` times are `time` | Sent as `08:00` | If text, convert |
| Unique: `daily_occupancy(date)`, `pricing_rules(room_type)`, `staffing_rules(department)`, `resort_settings(setting_key)`, `pricing_approvals(date,room_type)` | Needed to save without duplicates | Remove duplicates, then add the rule |
| `notifications.user_email` may be empty | New rows use `user_id` | `alter column user_email drop not null` |
| `notification_preferences.user_email` may be empty | Same | Same |
| `events.event_name` | The old code also tried `name` | Rename |
| `ethiopian_holidays` | Its columns are not known | Not used any more: holidays come from `data/ethiopian_holidays.csv` |
| `actual_vs_predicted`, `staffing_ratios` | Kept, not used. Anyone could write to the first one | Copy any good room numbers into `daily_occupancy` by hand |
