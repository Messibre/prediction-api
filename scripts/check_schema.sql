-- READ ONLY. Run this on the live database BEFORE the migrations (Supabase > SQL editor). It changes nothing.
-- Every row it returns needs a decision. No rows = the live tables match what the migrations expect.
with want(t, c, kind) as (values
 ('daily_occupancy','date','date'),('daily_occupancy','rooms_sold','number'),('daily_occupancy','adr','number'),
 ('events','id','id'),('events','date','date'),('events','event_name','text'),('events','event_type','text'),('events','expected_impact','text'),('events','source','text'),('events','description','text'),
 ('staff','staff_id','id'),('staff','name','text'),('staff','email','text'),('staff','department','text'),('staff','role','text'),('staff','hourly_rate','number'),('staff','availability','json'),('staff','is_active','boolean'),
 ('staff_schedule','id','id'),('staff_schedule','staff_id','id'),('staff_schedule','date','date'),('staff_schedule','shift_start','time'),('staff_schedule','shift_end','time'),('staff_schedule','department','text'),('staff_schedule','created_by','text'),
 ('staffing_rules','department','text'),('staffing_rules','guest_ratio','number'),('staffing_rules','min_staff','number'),('staffing_rules','max_staff','number'),('staffing_rules','hourly_rate','number'),
 ('staffing_ratios','department','text'),('staffing_ratios','guest_ratio','number'),('staffing_ratios','min_staff','number'),('staffing_ratios','max_staff','number'),('staffing_ratios','is_active','boolean'),
 ('staff_overrides','id','id'),('staff_overrides','date','date'),('staff_overrides','department','text'),('staff_overrides','recommended_count','number'),('staff_overrides','approved_count','number'),('staff_overrides','reason','text'),('staff_overrides','updated_by','text'),('staff_overrides','updated_at','timestamp'),
 ('pricing_rules','room_type','text'),('pricing_rules','base_rate','number'),('pricing_rules','low_demand_multiplier','number'),('pricing_rules','medium_demand_multiplier','number'),('pricing_rules','high_demand_multiplier','number'),('pricing_rules','weekend_multiplier','number'),('pricing_rules','holiday_multiplier','number'),('pricing_rules','is_active','boolean'),
 ('pricing_approvals','id','id'),('pricing_approvals','date','date'),('pricing_approvals','room_type','text'),('pricing_approvals','approved_price','number'),('pricing_approvals','created_at','timestamp'),
 ('forecast_overrides','id','id'),('forecast_overrides','date','date'),('forecast_overrides','original_prediction','number'),('forecast_overrides','new_prediction','number'),('forecast_overrides','reason','text'),('forecast_overrides','created_by','text'),('forecast_overrides','created_at','timestamp'),
 ('actual_vs_predicted','date','date'),
 ('feedback','id','id'),('feedback','date','date'),('feedback','guest_name','text'),('feedback','rating','number'),('feedback','comment','text'),('feedback','sentiment','text'),('feedback','source','text'),
 ('promotions','id','id'),('promotions','title','text'),('promotions','description','text'),('promotions','start_date','date'),('promotions','end_date','date'),('promotions','discount_percent','number'),('promotions','room_types','list'),('promotions','is_active','boolean'),
 ('notifications','id','id'),('notifications','type','text'),('notifications','title','text'),('notifications','message','text'),('notifications','related_url','text'),('notifications','is_read','boolean'),('notifications','created_at','timestamp'),
 ('notification_preferences','notification_type','text'),('notification_preferences','is_enabled','boolean'),('notification_preferences','channel','text'),
 ('audit_log','id','id'),('audit_log','admin_email','text'),('audit_log','action','text'),('audit_log','details','json'),('audit_log','created_at','timestamp'),
 ('resort_settings','setting_key','text'),('resort_settings','setting_value','json'),('resort_settings','updated_by','text'),('resort_settings','updated_at','timestamp'),
 ('chat_history','id','id'),('chat_history','session_id','text'),('chat_history','role','text'),('chat_history','content','text'),('chat_history','created_at','timestamp')),
kinds(kind, types) as (values
 ('id',array['bigint','integer']),('date',array['date']),('number',array['numeric','integer','bigint','double precision','real']),('text',array['text','character varying']),
 ('json',array['jsonb']),('boolean',array['boolean']),('time',array['time without time zone']),('timestamp',array['timestamp with time zone','timestamp without time zone']),('list',array['ARRAY']))
select 'column' as check, w.t||'.'||w.c as what, case when i.data_type is null then 'is missing' else 'is '||i.data_type||', expected '||array_to_string(k.types,' or ') end as problem
from want w join kinds k using (kind) left join information_schema.columns i on i.table_schema='public' and i.table_name=w.t and i.column_name=w.c
where i.data_type is null or i.data_type<>all(k.types)
union all
select 'unique rule', r.t||' ('||array_to_string(r.cols,',')||')', 'is missing. The API needs it to save without duplicates.'
from (values ('daily_occupancy',array['date']),('staffing_rules',array['department']),('pricing_rules',array['room_type']),('resort_settings',array['setting_key'])) r(t,cols)
where not exists (select 1 from pg_index x join pg_class c on c.oid=x.indrelid join pg_namespace n on n.oid=c.relnamespace and n.nspname='public'
  where c.relname=r.t and x.indisunique and x.indpred is null and (select array_agg(a.attname::text order by a.attname) from pg_attribute a where a.attrelid=c.oid and a.attnum=any(x.indkey))=r.cols);
-- Also check by hand for duplicates that would stop migration 0002:
--   select date, room_type, count(*) from pricing_approvals group by 1,2 having count(*)>1;
