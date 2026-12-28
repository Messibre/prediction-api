-- "user_email" stays optional and one-spelling departments that somebody changed later keep the new value.
begin;
alter table public.daily_occupancy drop constraint occupancy_range;
alter table public.pricing_approvals drop constraint price_positive;
alter table public.promotions drop constraint promo_dates, drop constraint promo_discount;
alter table public.feedback drop constraint feedback_rating;
alter table public.forecast_overrides drop constraint override_range;
drop table public.model_versions, public.forecast_history, public.chat_usage, public.chat_tickets;
drop index public.chat_history_session; alter table public.chat_history drop column user_id;
drop index public.audit_log_created; alter table public.audit_log drop column actor_id, drop column actor_role;
drop index public.notification_preferences_user_type; alter table public.notification_preferences drop column user_id;
drop index public.notifications_user; alter table public.notifications drop column user_id;
alter table public.events drop column created_by; alter table public.feedback drop column created_by; alter table public.promotions drop column created_by;
alter table public.daily_occupancy drop column updated_by, drop column updated_at;
drop index public.staff_overrides_one_current; alter table public.staff_overrides drop column is_current;
drop index public.forecast_overrides_one_current; alter table public.forecast_overrides drop column is_current;
do $$ declare r record; begin
  for r in select * from private.old_unique_rules loop begin
    execute case when r.how like 'CREATE%' then r.how else format('alter table public.%I add constraint %I %s', r.tbl, r.name, r.how) end;
  exception when unique_violation then raise notice 'The old rule % on % is not put back: some days now have several rows.', r.name, r.tbl; end; end loop; end $$;
drop index if exists public.pricing_approvals_date_room;
insert into public.pricing_approvals select * from private.old_pricing_approvals;
alter table public.pricing_approvals drop column suggested_price, drop column note, drop column approved_by, drop column updated_at;
drop index public.staff_schedule_one_shift_a_day; drop index public.staff_schedule_date;
alter table public.staff_schedule drop column status, drop column source, drop column published_at, drop column updated_at;
update public.staffing_rules set guest_ratio=(values_before->>'guest_ratio')::numeric, min_staff=(values_before->>'min_staff')::int,
  max_staff=(values_before->>'max_staff')::int, department=values_before->>'department' where values_before is not null;
alter table public.staffing_rules drop column is_active, drop column required_role, drop column rate_confirmed_at, drop column values_before;
alter table public.resort_settings drop column confirmed_at;
do $$ declare t text; begin
  foreach t in array array['staff','staff_schedule','staff_overrides'] loop
    execute format('update public.%I set department=department_before where department_before is not null and department=private.norm_dept(department_before)', t);
    execute format('alter table public.%I drop column department_before', t);
  end loop; end $$;
drop table public.app_users;
drop schema private cascade;
commit;
