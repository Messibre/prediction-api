-- WARNING: this removes the access rules. It does NOT give anon access back, on purpose.
begin;
drop view public.forecast_before;
drop function public.set_forecast_override(date,numeric,numeric,text), public.set_staff_override(date,text,int,int,text), public.clear_staff_override(date,text),
  public.replace_draft_schedule(date,date,jsonb,int), public.publish_schedule(date,date), public.use_chat_ticket(text),
  public.count_chat_question(uuid,date,int,int), public.activate_model(text,text);
do $$ declare p record; begin
  for p in select tgname,relname from pg_trigger t join pg_class c on c.oid=t.tgrelid join pg_namespace n on n.oid=c.relnamespace where n.nspname='public' and tgname in ('a_stamp','z_audit','b_keep_owner','b_no_future') loop
    execute format('drop trigger %I on public.%I', p.tgname,p.relname); end loop;
  for p in select policyname,tablename from pg_policies where schemaname='public' and policyname in ('lead_all','lead_read','owner_insert','owner_update','own_account','own_staff_row','own_published_shifts','own_notifications','own_preferences','own_chat','trainer_read','trainer_insert') loop
    execute format('drop policy %I on public.%I', p.policyname,p.tablename); end loop; end $$;
-- Put the earlier rules back. People still get no table rights, so nothing opens by itself.
revoke all on all tables in schema public from anon, authenticated;
do $$ declare p record; begin
  for p in select * from private.policies_before loop
    execute format('create policy %I on public.%I as %s for %s to %s', p.policyname,p.tablename,p.permissive,p.cmd,(select string_agg(case when r='public' then r::text else quote_ident(r) end,',') from unnest(p.roles) r))
      ||coalesce(' using ('||p.qual||')','')||coalesce(' with check ('||p.with_check||')',''); end loop; end $$;
drop table private.policies_before;
grant update,delete,truncate on public.audit_log to service_role;
drop function private.audit_summary(text,jsonb), private.keep_one_owner(), private.no_future_rooms(), private.audit_row(), private.stamp_actor(), private.is_owner(), private.is_lead(), private.my_staff_id(), private.app_role(), private.active_uid(), private.actor_email(), private.uid(), private.claims();
revoke all on all tables in schema public from trainer;
revoke usage on schema public from trainer;
revoke usage on schema private from trainer;
revoke trainer from authenticator;
drop role trainer;
commit;
notify pgrst, 'reload schema';
