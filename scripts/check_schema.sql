-- READ ONLY. Run this on the live database BEFORE the migrations (Supabase > SQL editor). It changes nothing.
-- Read every row:
--   "2 repaired by 0001"  nothing to do, the migration fixes it.
--   "1 STOP"              solve this first. Most of these also stop migration 0001, which then changes nothing.
--   "3 ..."               what will change, or what to look at.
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
select case when i.data_type is null and (w.t='feedback' and to_regclass('public.feedback') is null or w.t||'.'||w.c in ('events.id','events.description')) then '2 repaired by 0001' else '1 STOP' end as check, w.t||'.'||w.c as what, case when i.data_type is null then 'is missing' else 'is '||i.data_type||', expected '||array_to_string(k.types,' or ') end as problem
from want w join kinds k using (kind) left join information_schema.columns i on i.table_schema='public' and i.table_name=w.t and i.column_name=w.c
where i.data_type is null or i.data_type<>all(k.types)
union all
select case when r.t in ('staffing_rules','pricing_rules') then '2 repaired by 0001' else '1 STOP' end, r.t||' ('||array_to_string(r.cols,',')||')', 'has no unique rule yet. The API needs it to save without duplicates.'
from (values ('daily_occupancy',array['date']),('staffing_rules',array['department']),('pricing_rules',array['room_type']),('resort_settings',array['setting_key'])) r(t,cols)
where not exists (select 1 from pg_index x join pg_class c on c.oid=x.indrelid join pg_namespace n on n.oid=c.relnamespace and n.nspname='public'
  where c.relname=r.t and x.indisunique and x.indpred is null and (select array_agg(a.attname::text order by a.attname) from pg_attribute a where a.attrelid=c.oid and a.attnum=any(x.indkey))=r.cols)
union all
select '3 old rule', tablename||': '||policyname, 'is a rule for '||array_to_string(roles,',')||'. Migration 0003 writes it down and removes it.' from pg_policies where schemaname='public'
union all
select '3 not known', c.relname, 'is not used by this app. Migration 0003 closes it for anon and logged-in people. Does another app need it?'
from pg_class c where c.relnamespace='public'::regnamespace and c.relkind in ('r','v','m','p','f') and c.relname not in (select t from want)
  and c.relname not in ('guest_feedback','ethiopian_holidays','app_users','chat_tickets','chat_usage','forecast_history','forecast_before','model_versions')
  and (has_table_privilege('anon',c.oid,'select,insert,update,delete') or has_table_privilege('authenticated',c.oid,'select,insert,update,delete'))
union all
select '3 not known', p.oid::regprocedure::text, 'is a function with full rights that people can call. Migration 0003 closes it.'
from pg_proc p where p.pronamespace='public'::regnamespace and p.prosecdef and has_function_privilege('anon',p.oid,'execute')
  and not exists (select 1 from pg_depend d where d.objid=p.oid and d.deptype='e')
union all
select '3 duplicates', 'pricing_approvals '||date||' '||room_type, 'has '||count(*)||' prices. The newest is used, the others move to a side table.' from public.pricing_approvals group by date,room_type having count(*)>1
union all
select '3 duplicates', 'forecast_overrides '||date, 'has '||count(*)||' values. The newest is used, the others are kept.' from public.forecast_overrides group by date having count(*)>1
union all
select '3 duplicates', 'staff_overrides '||date||' '||department, 'has '||count(*)||' values. The newest is used, the others are kept.' from public.staff_overrides group by date,department having count(*)>1
union all
select '1 STOP', t||': '||k, 'has '||n||' rows with different values. Only you know which is right.'||case when t='pricing_rules' then ' Choose with scripts/choose_prices.sql.' else ' Delete the others.' end||' Rows: '||rows
from (select 'staffing_rules' t, department k, count(*) n, string_agg(to_jsonb(x)::text,' | ') rows from public.staffing_rules x group by department having count(distinct to_jsonb(x)-'{id,created_at,updated_at}'::text[])>1
  union all select 'pricing_rules', room_type, count(*), string_agg(to_jsonb(x)::text,' | ') from public.pricing_rules x group by room_type having count(distinct to_jsonb(x)-'{id,created_at,updated_at}'::text[])>1) d
union all
select case when k.pk then '1 STOP' else '2 repaired by 0001' end, c.table_name||'.'||c.column_name, 'must always be filled, but the app may leave it empty.'
  ||case when k.pk then ' It is part of the main key: give it a default.' else ' 0001 lets it be empty. No value changes.' end
from information_schema.columns c cross join lateral (select exists (select 1 from pg_index x join pg_attribute a on a.attrelid=x.indrelid and a.attnum=any(x.indkey)
    where x.indrelid=('public.'||quote_ident(c.table_name))::regclass and x.indisprimary and a.attname=c.column_name) pk) k
where c.table_schema='public' and c.is_nullable='NO' and c.is_identity='NO' and c.is_generated='NEVER'
  and c.table_name in (select t from want) and c.table_name not in ('actual_vs_predicted','staffing_ratios')
  and (c.table_name||'.'||c.column_name=any(array['daily_occupancy.adr','events.event_type','events.expected_impact','events.description','staff.email','staff.role','staff.hourly_rate','staff.availability','staffing_rules.max_staff','staffing_rules.hourly_rate','staff_overrides.recommended_count','staff_overrides.reason','forecast_overrides.original_prediction','forecast_overrides.reason','promotions.description','feedback.guest_name','feedback.source','notifications.related_url'])
    or c.column_default is null and c.table_name||'.'||c.column_name<>all(array['events.date','events.event_name','daily_occupancy.date','staff.name','staff.department','staff.is_active','staff_schedule.staff_id','staff_schedule.date','staff_schedule.shift_start','staff_schedule.shift_end','staff_schedule.department','staff_schedule.created_by','staffing_rules.department','staffing_rules.guest_ratio','staffing_rules.min_staff','staff_overrides.date','staff_overrides.department','staff_overrides.approved_count','forecast_overrides.date','forecast_overrides.new_prediction','pricing_rules.room_type','pricing_rules.base_rate','pricing_rules.low_demand_multiplier','pricing_rules.medium_demand_multiplier','pricing_rules.high_demand_multiplier','pricing_rules.weekend_multiplier','pricing_rules.holiday_multiplier','pricing_rules.is_active','pricing_approvals.date','pricing_approvals.room_type','pricing_approvals.approved_price','promotions.title','promotions.start_date','promotions.end_date','promotions.discount_percent','promotions.room_types','promotions.is_active','notifications.type','notifications.title','notifications.message','notifications.user_email','notification_preferences.notification_type','notification_preferences.is_enabled','notification_preferences.user_email','audit_log.action','audit_log.details','audit_log.admin_email','resort_settings.setting_key','resort_settings.setting_value','chat_history.session_id','chat_history.role','chat_history.content','feedback.date','feedback.rating','feedback.comment','feedback.sentiment']))
union all
select '1 STOP', c.relname, 'has a unique rule that is too strict: '||pg_get_indexdef(x.indexrelid)
from pg_index x join pg_class c on c.oid=x.indrelid where c.relnamespace='public'::regnamespace and x.indisunique
  and c.relname in ('events','feedback','promotions','notifications','chat_history','audit_log')
  and (select array_agg(a.attname::text) from pg_attribute a where a.attrelid=c.oid and a.attnum=any(x.indkey))
      <@ array['date','title','type','user_email','session_id','role','action','event_type','guest_name','source']
union all
select '3 info', c.conrelid::regclass::text||': '||c.conname, 'is an old limit. Compare it with the new names and values: '||pg_get_constraintdef(c.oid)
from pg_constraint c where c.connamespace='public'::regnamespace and c.contype in ('c','f') and c.conname<>'staff_schedule_staff_id_fkey'
  and c.conrelid in (select to_regclass('public.'||t) from (select distinct t from want) w)
union all
select '3 info', c.table_name||' columns', string_agg(c.column_name||' '||c.data_type||case when c.is_nullable='NO' then ' (must be filled)' else '' end, ', ' order by c.ordinal_position)
  ||'. Rows: '||(xpath('/row/n/text()', query_to_xml('select count(*) n from public.'||c.table_name,false,true,'')))[1]::text
  ||case when c.table_name='guest_feedback' then '. Migration 0001 copies the rows into "feedback" and leaves this table as it is.' else '' end
from information_schema.columns c where c.table_schema='public' and c.table_name in ('guest_feedback','events','staffing_rules','pricing_rules') group by c.table_name
union all
select '3 info', 'department '||t||': '||coalesce(department,'(empty)'), 'is used '||n||' times. Compare the names: after the migration they are front_desk, housekeeping, f_and_b, maintenance, or the old name in small letters.'
from (select 'staff' t,department,count(*) n from public.staff group by 2 union all select 'staffing_rules',department,count(*) from public.staffing_rules group by 2
  union all select 'staff_schedule',department,count(*) from public.staff_schedule group by 2) d
where coalesce(department,'') not in ('front_desk','housekeeping','f_and_b','maintenance')
order by 1, 2
;
-- If this stops with "relation does not exist", that table is missing. Note its name: migration 0001 will create it.
