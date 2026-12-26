-- Phase 11: Strict RLS hardening — revoke anon/authenticated privileges and drop legacy permissive USING (true) policies
-- Targets every real WAF schema table created across Phases 1–10.

DO $$
DECLARE
    tbl TEXT;
    pol RECORD;
    target_tables TEXT[] := ARRAY[
        'threats',
        'security_rules',
        'request_logs',
        'analytics',
        'alerts',
        'ml_models',
        'decision_evidence',
        'waf_runtime_events',
        'waf_security_audit'
    ];
BEGIN
    FOREACH tbl IN ARRAY target_tables LOOP
        IF to_regclass('public.' || tbl) IS NOT NULL THEN
            EXECUTE format('ALTER TABLE public.%I ENABLE ROW LEVEL SECURITY;', tbl);
            EXECUTE format('ALTER TABLE public.%I FORCE ROW LEVEL SECURITY;', tbl);
            EXECUTE format('REVOKE ALL ON TABLE public.%I FROM anon, authenticated;', tbl);

            -- Drop any legacy permissive policies so no broad USING (true) / WITH CHECK (true) rules survive
            FOR pol IN
                SELECT policyname
                FROM pg_policies
                WHERE schemaname = 'public' AND tablename = tbl
            LOOP
                EXECUTE format('DROP POLICY IF EXISTS %I ON public.%I;', pol.policyname, tbl);
            END LOOP;

            -- Enforce strict server-side service_role only access
            EXECUTE format(
                'CREATE POLICY %I ON public.%I FOR ALL TO service_role USING ((auth.jwt() ->> ''role'') = ''service_role'') WITH CHECK ((auth.jwt() ->> ''role'') = ''service_role'');',
                tbl || '_service_role_only',
                tbl
            );
        ELSE
            RAISE WARNING 'Phase 11 RLS hardening: expected table public.% not found; skipping', tbl;
        END IF;
    END LOOP;
END $$;
