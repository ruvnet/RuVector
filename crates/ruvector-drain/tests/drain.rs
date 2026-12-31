use ruvector_drain::{Change, ClusterId, Drain, DrainConfig, WILDCARD};

fn drain() -> Drain {
    Drain::new(DrainConfig::default())
}

#[test]
fn similar_lines_merge_and_variable_tokens_become_wildcards() {
    let mut d = drain();
    let a = d.add("upstream timeout after 1200 ms calling api-a-3f2c1");
    assert_eq!(a.change, Change::Created);
    let b = d.add("upstream timeout after 87 ms calling fraud-b-9e0d4");
    assert_eq!(b.cluster_id, a.cluster_id);
    assert_eq!(b.change, Change::TemplateChanged);
    let c = d.add("upstream timeout after 5 ms calling ledger-c-00aa1");
    assert_eq!(c.change, Change::Unchanged);
    assert_eq!(
        d.template(a.cluster_id).unwrap(),
        "upstream timeout after <*> ms calling <*>"
    );
    assert_eq!(d.cluster(a.cluster_id).unwrap().size(), 3);
    assert_eq!(d.len(), 1);
    assert_eq!(d.lines_seen(), 3);
}

#[test]
fn different_token_counts_never_merge() {
    let mut d = drain();
    let a = d.add("request failed with status 503");
    let b = d.add("request failed with status 502 after 3 retries calling api");
    assert_ne!(a.cluster_id, b.cluster_id);
}

#[test]
fn dissimilar_lines_of_equal_length_stay_apart() {
    let mut d = drain();
    // Same first token, so same leaf; only 1 of 4 tokens equal (0.25 < 0.4).
    let a = d.add("pod api-1 OOMKilled now");
    let b = d.add("pod restarted three times");
    assert_ne!(a.cluster_id, b.cluster_id);
    assert_eq!(d.len(), 2);
}

#[test]
fn sim_threshold_controls_merging() {
    let lines = ["disk usage on host-a high", "cpu usage on host-b low"];
    // 2 of 5 tokens equal: 0.4.
    let mut loose = Drain::new(DrainConfig {
        sim_threshold: 0.4,
        depth: 3,
        ..DrainConfig::default()
    });
    let mut strict = Drain::new(DrainConfig {
        sim_threshold: 0.5,
        depth: 3,
        ..DrainConfig::default()
    });
    for l in lines {
        loose.add(l);
        strict.add(l);
    }
    assert_eq!(loose.len(), 1);
    assert_eq!(strict.len(), 2);
}

#[test]
fn routing_by_first_token_keeps_different_prefixes_apart() {
    let mut d = drain();
    // Identical apart from the first token, which routes them to different
    // leaves (depth 4 routes by the first token).
    let a = d.add("ALERT disk usage at 91%");
    let b = d.add("NOTICE disk usage at 91%");
    assert_ne!(a.cluster_id, b.cluster_id);
}

#[test]
fn numeric_first_tokens_route_to_the_wildcard_branch() {
    let mut d = drain();
    let a = d.add("12:00:01 worker started");
    let b = d.add("12:00:02 worker started");
    assert_eq!(a.cluster_id, b.cluster_id);
    assert_eq!(d.template(a.cluster_id).unwrap(), "<*> worker started");

    let mut no_param = Drain::new(DrainConfig {
        parametrize_numeric_tokens: false,
        ..DrainConfig::default()
    });
    let a = no_param.add("12:00:01 worker started");
    let b = no_param.add("12:00:02 worker started");
    assert_ne!(a.cluster_id, b.cluster_id);
}

#[test]
fn max_children_overflow_goes_to_the_wildcard_child() {
    let mut d = Drain::new(DrainConfig {
        max_children: 3,
        ..DrainConfig::default()
    });
    // Two named children, then the wildcard takes the last slot; later
    // first tokens all share the wildcard leaf and merge there.
    d.add("alpha thing happened");
    d.add("beta thing happened");
    let c = d.add("gamma thing happened");
    let e = d.add("delta thing happened");
    assert_eq!(c.cluster_id, e.cluster_id);
    assert_eq!(d.template(c.cluster_id).unwrap(), "<*> thing happened");
    assert_eq!(d.len(), 3);
}

#[test]
fn max_clusters_evicts_the_least_recently_matched() {
    let mut d = Drain::new(DrainConfig {
        max_clusters: Some(2),
        ..DrainConfig::default()
    });
    let a = d.add("alpha one two");
    let b = d.add("beta one two");
    d.add("alpha one two"); // a is now more recent than b
    let c = d.add("gamma one two");
    assert_eq!(c.evicted, Some(b.cluster_id));
    assert_eq!(d.len(), 2);
    assert!(d.cluster(b.cluster_id).is_none());
    assert!(d.cluster(a.cluster_id).is_some());
    // Ids are not reused, and an evicted template can be learned again.
    let b2 = d.add("beta one two");
    assert_eq!(b2.change, Change::Created);
    assert_eq!(b2.evicted, Some(a.cluster_id));
    assert_eq!(b2.cluster_id, ClusterId(4));
}

#[test]
fn match_line_does_not_learn() {
    let mut d = drain();
    let a = d.add("user 1 logged in");
    d.add("user 2 logged in");
    assert_eq!(d.match_line("user 99 logged in"), Some(a.cluster_id));
    assert_eq!(d.match_line("user 99 logged out"), None);
    assert_eq!(d.match_line("user logged in"), None);
    assert_eq!(d.lines_seen(), 2);
    assert_eq!(d.cluster(a.cluster_id).unwrap().size(), 2);
}

#[test]
fn match_line_falls_back_to_templates_routed_elsewhere() {
    let mut d = drain();
    // Numeric first tokens build "<*> a b" in the wildcard leaf.
    let general = d.add("12 a b");
    d.add("13 a b");
    assert_eq!(d.template(general.cluster_id).unwrap(), "<*> a b");
    // "alpha" gets a leaf of its own, holding a template that does not fit.
    d.add("alpha a c");
    // "alpha a b" routes to the alpha leaf, finds nothing there, and the
    // fallback scan finds the general template.
    assert_eq!(d.match_line("alpha a b"), Some(general.cluster_id));
    assert_eq!(d.match_line("alpha z z"), None);
}

#[test]
fn match_line_prefers_the_most_specific_template() {
    let mut d = drain();
    let general = d.add("12 a b");
    d.add("13 a b"); // "<*> a b"
    let specific = d.add("alpha a b");
    // Both fit "alpha a b"; the one without wildcards wins.
    assert_eq!(d.match_line("alpha a b"), Some(specific.cluster_id));
    assert_eq!(d.match_line("beta a b"), Some(general.cluster_id));
}

#[test]
fn wildcard_template_and_specific_template_both_fit() {
    let mut d = Drain::new(DrainConfig {
        depth: 3,
        ..DrainConfig::default()
    });
    let general = d.add("cache miss key a");
    d.add("cache miss key b"); // general becomes "cache miss key <*>"
    assert_eq!(
        d.template(general.cluster_id).unwrap(),
        "cache miss key <*>"
    );
    assert_eq!(d.match_line("cache miss key zzz"), Some(general.cluster_id));
}

#[test]
fn extra_delimiters_split_tokens() {
    let mut d = Drain::new(DrainConfig {
        extra_delimiters: vec!['=', ','],
        ..DrainConfig::default()
    });
    assert_eq!(d.tokenize("a=1,b=2  c"), ["a", "1", "b", "2", "c"]);
    let x = d.add("status=500,route=/a");
    let y = d.add("status=502,route=/b");
    assert_eq!(x.cluster_id, y.cluster_id);
    assert_eq!(d.template(x.cluster_id).unwrap(), "status <*> route <*>");
}

#[test]
fn empty_and_whitespace_lines_form_one_cluster() {
    let mut d = drain();
    let a = d.add("");
    let b = d.add("   \t ");
    assert_eq!(a.cluster_id, b.cluster_id);
    assert_eq!(d.template(a.cluster_id).unwrap(), "");
    assert_eq!(d.match_line(" "), Some(a.cluster_id));
}

#[test]
fn single_token_lines() {
    let mut d = drain();
    let a = d.add("ready");
    let b = d.add("starting");
    // 0 of 1 tokens equal: below the threshold.
    assert_ne!(a.cluster_id, b.cluster_id);
    assert_eq!(d.add("ready").change, Change::Unchanged);
}

#[test]
fn deterministic() {
    let lines: Vec<String> = (0..500)
        .map(|i| match i % 4 {
            0 => format!("request {} took {} ms", i, i * 7 % 300),
            1 => format!("cache miss for key k{}", i),
            2 => format!("worker-{} heartbeat ok", i % 9),
            _ => format!("connection reset by peer 10.0.{}.{}:443", i % 7, i % 250),
        })
        .collect();
    let run = || {
        let mut d = drain();
        let ids: Vec<ClusterId> = lines.iter().map(|l| d.add(l).cluster_id).collect();
        let templates: Vec<String> = d.clusters().map(|c| c.template()).collect();
        (ids, templates)
    };
    assert_eq!(run(), run());
    let (_, templates) = run();
    assert_eq!(templates.len(), 4, "{templates:?}");
    assert!(templates.iter().all(|t| t.contains(WILDCARD)));
}

#[test]
#[should_panic(expected = "depth")]
fn rejects_shallow_depth() {
    Drain::new(DrainConfig {
        depth: 2,
        ..DrainConfig::default()
    });
}
