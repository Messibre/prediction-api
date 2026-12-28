-- 0003: who may read and change what, and an audit log that cannot be faked.
begin;
create or replace function private.claims() returns jsonb language sql stable as $$
  select coalesce(nullif(current_setting('request.jwt.claims',true),''),'{}')::jsonb $$;
create or replace function private.uid() returns uuid language sql stable as $$ select nullif(private.claims()->>'sub','')::uuid $$;
create or replace function private.app_role() returns text language sql stable security definer set search_path='' as $$
  select role from public.app_users where user_id=private.uid() and is_active $$;
create or replace function private.my_staff_id() returns integer language sql stable security definer set search_path='' as $$
  select staff_id from public.app_users where user_id=private.uid() and is_active $$;
-- Empty for an account that was switched off, even while its login still works.
create or replace function private.active_uid() returns uuid language sql stable security definer set search_path='' as $$
  select user_id from public.app_users where user_id=private.uid() and is_active $$;
create or replace function private.actor_email() returns text language sql stable security definer set search_path='' as $$
  select coalesce((select email from public.app_users where user_id=private.uid()),private.claims()->>'email','system') $$;
create or replace function private.is_lead() returns boolean language sql stable as $$ select coalesce(private.app_role() in ('owner','manager'),false) $$;
create or replace function private.is_owner() returns boolean language sql stable as $$ select coalesce(private.app_role()='owner',false) $$;
grant usage on schema private to authenticated, service_role;
revoke all on all functions in schema private from public;
grant execute on all functions in schema private to authenticated, service_role;

-- Rules that are already in the live database would stay valid next to the new ones and could keep a table open.
-- They are written down here first, then removed. The down step puts them back.
create table private.policies_before as select * from pg_policies where schemaname='public';
do $$ declare r record; begin
  for r in select tablename,policyname from private.policies_before loop
    execute format('drop policy %I on public.%I', r.policyname, r.tablename); end loop;
  -- Tables, views and functions this app does not know are closed too, for people. The service key still works.
  for r in select c.oid::regclass::text as name from pg_class c where c.relnamespace='public'::regnamespace and c.relkind in ('r','v','m','p','f') loop
    execute format('revoke all on %s from public, anon, authenticated', r.name); end loop;
  for r in select p.oid::regprocedure::text as name from pg_proc p where p.pronamespace='public'::regnamespace and p.prosecdef
             and not exists (select 1 from pg_depend d where d.objid=p.oid and d.deptype='e') loop
    execute format('revoke all on function %s from public, anon, authenticated', r.name); end loop; end $$;
alter default privileges in schema public revoke all on tables from anon, authenticated;

-- Close every table to people without an account.
do $$ declare t record; begin
  for t in select tablename from pg_tables where schemaname='public' and tablename in (
    'daily_occupancy','events','ethiopian_holidays','staff','staff_schedule','staffing_rules','staffing_ratios','staff_overrides',
    'pricing_rules','pricing_approvals','forecast_overrides','actual_vs_predicted','feedback','promotions','notifications',
    'notification_preferences','audit_log','resort_settings','chat_history','app_users','chat_tickets','chat_usage','forecast_history','model_versions') loop
    execute format('alter table public.%I enable row level security', t.tablename);
    execute format('revoke all on public.%I from anon, authenticated', t.tablename);
  end loop; end $$;
revoke all on all sequences in schema public from anon;
grant usage on all sequences in schema public to authenticated;

-- The last forecast saved BEFORE each day. Accuracy uses only this.
create view public.forecast_before with (security_invoker=true) as
  select distinct on (target_date) target_date, made_on, predicted_rooms, model_version
  from public.forecast_history where made_on<target_date order by target_date, made_on desc;
revoke all on public.forecast_before from anon, authenticated;
grant select on public.forecast_before to authenticated;

-- Owner and manager: daily work.
do $$ declare t text; begin
  foreach t in array array['daily_occupancy','events','staff','staff_schedule','staff_overrides','pricing_rules','pricing_approvals','forecast_overrides','feedback','promotions'] loop
    execute format('grant select,insert,update,delete on public.%I to authenticated', t);
    execute format('create policy lead_all on public.%I for all to authenticated using (private.is_lead()) with check (private.is_lead())', t);
  end loop;
  foreach t in array array['ethiopian_holidays','staffing_ratios','staffing_rules','resort_settings','forecast_history','model_versions','actual_vs_predicted','audit_log'] loop
    execute format('grant select on public.%I to authenticated', t);
    execute format('create policy lead_read on public.%I for select to authenticated using (private.is_lead())', t);
  end loop;
  -- Owner only: settings and accounts.
  foreach t in array array['staffing_rules','resort_settings'] loop
    execute format('grant insert,update on public.%I to authenticated', t);
    execute format('create policy owner_insert on public.%I for insert to authenticated with check (private.is_owner())', t);
    execute format('create policy owner_update on public.%I for update to authenticated using (private.is_owner()) with check (private.is_owner())', t);
  end loop; end $$;
grant select,insert,update on public.app_users to authenticated;
create policy own_account on public.app_users for select to authenticated using (user_id=private.uid() or private.is_owner());
create policy owner_insert on public.app_users for insert to authenticated with check (private.is_owner());
create policy owner_update on public.app_users for update to authenticated using (private.is_owner()) with check (private.is_owner());
-- Staff: own row, own published shifts. Nothing else.
create policy own_staff_row on public.staff for select to authenticated using (staff_id=private.my_staff_id());
create policy own_published_shifts on public.staff_schedule for select to authenticated using (status='published' and staff_id=private.my_staff_id());
-- Everyone: own notifications, own preferences, own chat.
grant select,update,delete on public.notifications to authenticated;
create policy own_notifications on public.notifications for all to authenticated using (user_id=private.active_uid()) with check (user_id=private.active_uid());
grant select,insert,update on public.notification_preferences to authenticated;
create policy own_preferences on public.notification_preferences for all to authenticated using (user_id=private.active_uid()) with check (user_id=private.active_uid());
grant select on public.chat_history to authenticated;
create policy own_chat on public.chat_history for select to authenticated using (user_id=private.active_uid());

-- The training job: two tables, only the columns it needs, and it may register a model.
do $$ begin if not exists (select 1 from pg_roles where rolname='trainer') then create role trainer nologin noinherit; end if; end $$;
grant trainer to authenticator;
grant usage on schema public to trainer;
grant usage on schema private to trainer; -- the stamp trigger reads who is calling
grant execute on function private.claims(), private.actor_email() to trainer;
grant select (date,rooms_sold) on public.daily_occupancy to trainer;
grant select (date,event_name,event_type,expected_impact) on public.events to trainer;
grant select (version,metrics,status) on public.model_versions to trainer;
grant insert (version,hf_repo,hf_revision,file_path,sha256,trained_at,data_from,data_to,row_count,metrics,environment) on public.model_versions to trainer;
create policy trainer_read on public.daily_occupancy for select to trainer using (true);
create policy trainer_read on public.events for select to trainer using (true);
create policy trainer_read on public.model_versions for select to trainer using (true);
create policy trainer_insert on public.model_versions for insert to trainer with check (status='candidate');

-- Names in created_by / updated_by / approved_by always come from the verified login.
create or replace function private.stamp_actor() returns trigger language plpgsql as $$
declare who text := private.actor_email(); j jsonb := '{}'; begin
  if tg_op='INSERT' and to_jsonb(new) ? 'created_by' then j := j || jsonb_build_object('created_by',who); end if;
  if tg_op='UPDATE' and to_jsonb(new) ? 'created_by' then j := j || jsonb_build_object('created_by',to_jsonb(old)->'created_by'); end if;
  if to_jsonb(new) ? 'updated_by' then j := j || jsonb_build_object('updated_by',who); end if;
  if to_jsonb(new) ? 'approved_by' then j := j || jsonb_build_object('approved_by',who); end if;
  if to_jsonb(new) ? 'updated_at' then j := j || jsonb_build_object('updated_at',now()); end if;
  return jsonb_populate_record(new,j); end $$;

-- Each change writes its audit row in the same transaction. If the audit row fails, the change fails too.
-- Transactions in which one summary row replaces the many small ones. Only the functions below can write here. A person cannot,
-- so nobody can switch the audit log off for a change. Rows are removed again in the same transaction.
create table private.quiet (tx xid8 primary key);
create or replace function private.audit_row() returns trigger language plpgsql security definer set search_path='' as $$
declare o jsonb := case when tg_op<>'INSERT' then to_jsonb(old) end; n jsonb := case when tg_op<>'DELETE' then to_jsonb(new) end;
  hide text[] := array['guest_name','comment','created_at','updated_at','updated_by','department_before','values_before']; d jsonb; begin
  if exists (select 1 from private.quiet where tx=pg_current_xact_id()) then return null; end if;
  if tg_op='UPDATE' then
    select coalesce(jsonb_object_agg(k,jsonb_build_object('from',o->k,'to',n->k)),'{}') into d
      from jsonb_object_keys(n) k where o->k is distinct from n->k and k<>all(hide);
    if d='{}' then return null; end if;
    d := jsonb_build_object('changed',d);
  else d := jsonb_build_object('values',coalesce(n,o) - hide); end if;
  d := d || jsonb_strip_nulls(jsonb_build_object('id',coalesce(n->>'id',o->>'id',n->>'staff_id',n->>'setting_key',n->>'user_id',n->>'version'),
       'date',coalesce(n->>'date',o->>'date'),'name',coalesce(n->>'name',n->>'title',n->>'department',n->>'room_type',n->>'email',o->>'title')));
  insert into public.audit_log(admin_email,actor_id,actor_role,action,details)
    values (private.actor_email(),private.uid(),coalesce(private.app_role(),private.claims()->>'role','system'),
      tg_table_name||'.'||lower(tg_op),d);
  return null; end $$;
do $$ declare t text; begin
  foreach t in array array['daily_occupancy','events','staff','staff_schedule','staff_overrides','staffing_rules','pricing_rules','pricing_approvals','forecast_overrides','feedback','promotions','resort_settings','app_users','model_versions'] loop
    execute format('create trigger a_stamp before insert or update on public.%I for each row execute function private.stamp_actor()', t);
    execute format('create trigger z_audit after insert or update or delete on public.%I for each row execute function private.audit_row()', t);
  end loop; end $$;
revoke update,delete,truncate on public.audit_log from service_role;
revoke all on function private.audit_row(), private.stamp_actor() from authenticated;

-- An owner cannot lock everybody out.
create or replace function private.keep_one_owner() returns trigger language plpgsql security definer set search_path='' as $$ begin
  perform pg_advisory_xact_lock(hashtext('last_owner')); -- two owners switching each other off at the same moment
  if old.role='owner' and old.is_active and (new.role<>'owner' or not new.is_active)
     and not exists (select 1 from public.app_users where role='owner' and is_active and user_id<>old.user_id) then
    raise exception 'last_owner' using errcode='23514'; end if;
  return new; end $$;
create trigger b_keep_owner before update on public.app_users for each row execute function private.keep_one_owner();

-- Rooms sold are facts, so a future day is a mistake. It would also stop the training job.
create or replace function private.no_future_rooms() returns trigger language plpgsql as $$ begin
  if new.date>(now() at time zone 'Africa/Addis_Ababa')::date then raise exception 'future day' using errcode='23514'; end if;
  return new; end $$;
create trigger b_no_future before insert or update on public.daily_occupancy for each row execute function private.no_future_rooms();

-- Several-step changes, each done in one transaction with one clear audit row.
-- They run with the rights of the database owner, so each one checks the role itself, first. They write their own audit row:
-- there is no function a person could call to write a free text into the audit log.
create or replace function public.set_forecast_override(p_date date,p_rooms numeric,p_original numeric,p_reason text) returns void language plpgsql security definer set search_path='' as $$ begin
  if not private.is_lead() then raise exception 'not allowed' using errcode='42501'; end if;
  insert into private.quiet values (pg_current_xact_id()) on conflict do nothing;
  update public.forecast_overrides set is_current=false where date=p_date and is_current;
  delete from private.quiet where tx=pg_current_xact_id();
  insert into public.forecast_overrides(date,original_prediction,new_prediction,reason) values (p_date,p_original,p_rooms,p_reason); end $$;
create or replace function public.set_staff_override(p_date date,p_department text,p_recommended int,p_approved int,p_reason text) returns void language plpgsql security definer set search_path='' as $$ begin
  if not private.is_lead() then raise exception 'not allowed' using errcode='42501'; end if;
  insert into private.quiet values (pg_current_xact_id()) on conflict do nothing;
  update public.staff_overrides set is_current=false where date=p_date and department=p_department and is_current;
  delete from private.quiet where tx=pg_current_xact_id();
  insert into public.staff_overrides(date,department,recommended_count,approved_count,reason) values (p_date,p_department,p_recommended,p_approved,p_reason); end $$;
create or replace function public.clear_staff_override(p_date date,p_department text) returns boolean language plpgsql as $$ begin
  update public.staff_overrides set is_current=false where date=p_date and department=p_department and is_current;
  return found; end $$;
create or replace function public.replace_draft_schedule(p_start date,p_end date,p_shifts jsonb,p_unfilled int) returns int language plpgsql security definer set search_path='' as $$ declare c int; old jsonb; begin
  if not private.is_lead() then raise exception 'not allowed' using errcode='42501'; end if;
  insert into private.quiet values (pg_current_xact_id()) on conflict do nothing;
  select jsonb_agg(jsonb_build_object('staff_id',staff_id,'date',date,'shift_start',shift_start,'shift_end',shift_end,'department',department)) into old
    from public.staff_schedule where date between p_start and p_end and status='draft' and source='legacy';
  delete from public.staff_schedule where date between p_start and p_end and status='draft' and source in ('generated','legacy');
  insert into public.staff_schedule(staff_id,date,shift_start,shift_end,department,status,source)
    select (s->>'staff_id')::integer,(s->>'date')::date,(s->>'shift_start')::time,(s->>'shift_end')::time,s->>'department','draft','generated' from jsonb_array_elements(p_shifts) s;
  get diagnostics c = row_count;
  insert into public.audit_log(admin_email,actor_id,actor_role,action,details)
      values (private.actor_email(),private.uid(),private.app_role(),'schedule.generated',jsonb_build_object('start_date',p_start,'end_date',p_end,'shifts',c,'unfilled',p_unfilled,'old_shifts_replaced',coalesce(old,'[]')));
  delete from private.quiet where tx=pg_current_xact_id();
  return c; end $$;
create or replace function public.publish_schedule(p_start date,p_end date) returns setof integer language plpgsql security definer set search_path='' as $$ declare ids integer[]; begin
  if not private.is_lead() then raise exception 'not allowed' using errcode='42501'; end if;
  insert into private.quiet values (pg_current_xact_id()) on conflict do nothing;
  with u as (update public.staff_schedule set status='published',published_at=now() where date between p_start and p_end and status='draft' returning staff_id)
    select array_agg(staff_id) into ids from u;
  if ids is not null then insert into public.audit_log(admin_email,actor_id,actor_role,action,details)
      values (private.actor_email(),private.uid(),private.app_role(),'schedule.published',jsonb_build_object('start_date',p_start,'end_date',p_end,'shifts',cardinality(ids))); end if;
  delete from private.quiet where tx=pg_current_xact_id();
  return query select unnest(coalesce(ids,'{}')); end $$;

-- Server-only helpers.
create or replace function public.use_chat_ticket(p_hash text) returns uuid language sql as $$
  update public.chat_tickets set used_at=now() where ticket_hash=p_hash and used_at is null and expires_at>now() returning user_id $$;
create or replace function public.count_chat_question(p_user uuid,p_day date,p_user_limit int,p_total_limit int) returns text language plpgsql as $$ declare q int; t int; begin
  perform pg_advisory_xact_lock(hashtext('chat_usage'));
  select coalesce(sum(questions),0),coalesce(sum(questions) filter (where user_id=p_user),0) into t,q from public.chat_usage where day=p_day;
  if q>=p_user_limit then return 'user_limit'; end if;
  if t>=p_total_limit then return 'total_limit'; end if;
  insert into public.chat_usage values (p_user,p_day,1) on conflict (user_id,day) do update set questions=public.chat_usage.questions+1;
  return 'ok'; end $$;
create or replace function public.activate_model(p_version text,p_actor text) returns void language plpgsql security definer set search_path='' as $$ begin
  insert into private.quiet values (pg_current_xact_id()) on conflict do nothing;
  update public.model_versions set status='previous' where status='current' and version<>p_version;
  update public.model_versions set status='current',activated_at=now(),activated_by=p_actor where version=p_version;
  if not found then raise exception 'unknown model version'; end if;
  insert into public.audit_log(admin_email,actor_role,action,details) values (p_actor,'system','model.activated',jsonb_build_object('version',p_version));
  delete from private.quiet where tx=pg_current_xact_id(); end $$;
do $$ declare f text; begin
  foreach f in array array['set_forecast_override(date,numeric,numeric,text)','set_staff_override(date,text,int,int,text)','clear_staff_override(date,text)','replace_draft_schedule(date,date,jsonb,int)','publish_schedule(date,date)','use_chat_ticket(text)','count_chat_question(uuid,date,int,int)','activate_model(text,text)'] loop
    execute format('revoke all on function public.%s from public, anon, authenticated', f);
    execute format('grant execute on function public.%s to service_role', f);
  end loop;
  foreach f in array array['set_forecast_override(date,numeric,numeric,text)','set_staff_override(date,text,int,int,text)','clear_staff_override(date,text)','replace_draft_schedule(date,date,jsonb,int)','publish_schedule(date,date)'] loop
    execute format('grant execute on function public.%s to authenticated', f); end loop; end $$;
-- Postgres lets everybody run a new function. Take that back for all helpers; what a role needs was given by name above.
revoke all on all functions in schema private from public;
commit;
notify pgrst, 'reload schema';
