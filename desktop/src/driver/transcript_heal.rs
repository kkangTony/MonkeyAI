// 会话 transcript 自愈:在引擎 session/create(恢复)前,把
// <engine_dir>/sessions/<id>/messages.jsonl 里被截断流毒化的残缺
// tool call 修掉,避免之后每轮重放 provider 都 400、会话永久卡死。
//
// 根因:引擎(Go sidecar)流式应答在 tool_call arguments 传完前被
// 截断(大上下文/provider 超时/网关 read timeout),把残缺 assistant
// tool_call(空串或截断 JSON 片段)连同其失败的 tool_result 写进
// messages.jsonl。OpenAI 兼容接口校验 tool_calls[].function.arguments
// 必须合法 JSON,空串/截断片段不合法 → 400,毒记录一直在历史里,
// 之后每一轮都 400。
//
// 引擎是预编译二进制,本机无 Go 工具链,无法改其落盘/重放路径;壳侧
// 做等价拦截:
//   改动 1(治本):tool_use.input 非对象(空串/截断/数组/null)→ 归一化为 {}
//   改动 2(兜底):有 tool_use 但无对应 tool_result 的悬挂调用 → 补
//     "[Tool call interrupted before completion]" 的 tool_result
//
// 幂等:无脏数据不写盘;已修复过的文件二次自愈不重复写。

use serde_json::{Value, json};
use std::collections::HashSet;
use std::path::Path;

/// 自愈结果统计(调用方用于日志,不影响控制流)。
#[derive(Default, Debug, Clone, Copy)]
pub(super) struct HealStats {
    /// 被归一化为 {} 的残缺 input 数。
    pub(super) normalized_inputs: u32,
    /// 补上的悬挂 tool_result 条数。
    pub(super) patched_results: u32,
    /// 是否实际写了盘(false = 无脏数据或写失败,调用方忽略即可)。
    pub(super) changed: bool,
}

/// 悬挂 tool_call 的补位文案(与任务说明约定一致)。
const DANGLING_PLACEHOLDER: &str = "[Tool call interrupted before completion]";

/// 自愈单个会话的 messages.jsonl。
///
/// 文件缺失/读取失败时静默返回 default(空会话或尚未创建,无需自愈)。
/// 有脏数据时重写文件(LF 行尾,与引擎写出的格式一致);无脏数据不碰文件。
pub(super) fn heal_session_transcript(path: &Path) -> HealStats {
    let original = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(_) => return HealStats::default(),
    };
    let lines: Vec<&str> = original.lines().collect();
    if lines.is_empty() {
        return HealStats::default();
    }

    // 第一遍:收集所有 tool_result 的 tool_call_id(判断悬挂用)。
    let mut result_ids: HashSet<String> = HashSet::new();
    for line in &lines {
        let Ok(v) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        for block in content_blocks(&v) {
            if block.get("type").and_then(Value::as_str) == Some("tool_result") {
                if let Some(id) = block.get("tool_call_id").and_then(Value::as_str) {
                    result_ids.insert(id.to_string());
                }
            }
        }
    }

    // 第二遍:逐行修复,收集输出。
    let mut out_lines: Vec<String> = Vec::with_capacity(lines.len());
    let mut stats = HealStats::default();
    let mut any_dirty = false;

    for line in &lines {
        let Ok(mut v) = serde_json::from_str::<Value>(line) else {
            // 非 JSON 行(不应存在)原样保留
            out_lines.push(line.to_string());
            continue;
        };
        let mut row_changed = false;
        let mut dangling_ids: Vec<String> = Vec::new();

        // 改动 1:tool_use.input 非对象 → 归一化为 {}
        if let Some(blocks) = v.get_mut("content_v2").and_then(Value::as_array_mut) {
            for block in blocks.iter_mut() {
                if block.get("type").and_then(Value::as_str) != Some("tool_use") {
                    continue;
                }
                // input 缺键/非对象 → 归一化。字符串形态(引擎把累积的
                // arguments 原串落盘)先尝试 JSON.parse:能解析成对象的保留,
                // 空串/截断片段/数组一律归一化为 {}。
                if !block.get("input").is_some_and(|x| x.is_object()) {
                    let normalized = block
                        .get("input")
                        .and_then(Value::as_str)
                        .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
                        .filter(|v| v.is_object())
                        .unwrap_or_else(|| json!({}));
                    block["input"] = normalized;
                    row_changed = true;
                    stats.normalized_inputs += 1;
                }
                // 改动 2:收集悬挂 id
                if let Some(id) = block.get("tool_call_id").and_then(Value::as_str) {
                    if !result_ids.contains(id) {
                        dangling_ids.push(id.to_string());
                    }
                }
            }
        }

        if row_changed || !dangling_ids.is_empty() {
            any_dirty = true;
            // 悬挂调用补 tool_result:在 tool_use 所在行之后插入一条
            // role=tool 的消息(与引擎真实写出的 tool_result 行同构)。
            let mut fixed = serde_json::to_string(&v).unwrap_or_else(|_| line.to_string());
            if !dangling_ids.is_empty() {
                let ts = v.get("ts").and_then(Value::as_i64).unwrap_or(0);
                let results: Vec<Value> = dangling_ids
                    .iter()
                    .map(|id| {
                        json!({
                            "type": "tool_result",
                            "text": DANGLING_PLACEHOLDER,
                            "tool_call_id": id,
                        })
                    })
                    .collect();
                let placeholder = json!({
                    "v": 2,
                    "type": "message",
                    "role": "tool",
                    "content_v2": results,
                    "ts": ts,
                });
                fixed.push_str("\n");
                fixed.push_str(
                    &serde_json::to_string(&placeholder).unwrap_or_default(),
                );
                stats.patched_results += dangling_ids.len() as u32;
            }
            out_lines.push(fixed);
        } else {
            // 未改动:保留原始字节(避免 JSON 重序列化改变字段顺序)
            out_lines.push(line.to_string());
        }
    }

    if !any_dirty {
        return stats;
    }

    let new_content = out_lines.join("\n") + "\n";
    match std::fs::write(path, new_content) {
        Ok(()) => stats.changed = true,
        Err(e) => {
            eprintln!(
                "[desktop] transcript 自愈写盘失败({}): {e}",
                path.display()
            );
        }
    }
    stats
}

/// 对引擎会话目录的 messages.jsonl 做自愈(便捷入口)。
pub(super) fn heal_engine_session(engine_dir: &Path, engine_id: &str) -> HealStats {
    let path = engine_dir.join("sessions").join(engine_id).join("messages.jsonl");
    if !path.is_file() {
        return HealStats::default();
    }
    let stats = heal_session_transcript(&path);
    if stats.normalized_inputs > 0 || stats.patched_results > 0 {
        eprintln!(
            "[desktop] 会话 {engine_id} transcript 自愈:归一化 {} 个残缺 input,补 {} 条悬挂 tool_result",
            stats.normalized_inputs,
            stats.patched_results,
        );
    }
    stats
}

/// 取 v2 消息的 content_v2 块数组(缺失时返回空)。
fn content_blocks(v: &Value) -> &[Value] {
    static EMPTY: [Value; 0] = [];
    v.get("content_v2")
        .and_then(Value::as_array)
        .map(|a| a.as_slice())
        .unwrap_or(&EMPTY)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "transcript-heal-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// 构造:一条 assistant tool_use(input 为截断片段)+ 一条正常 user 消息
    /// + 一条悬挂 tool_use(无对应 tool_result)。
    fn poison_lines() -> Vec<String> {
        vec![
            json!({"v":2,"type":"tool_execution_start","role":"assistant",
                   "content_v2":[{"type":"tool_use","tool_call_id":"call_1",
                                  "tool_name":"Grep",
                                  "input":"{\"pattern\":\"abc\""}],
                   "ts":1})
            .to_string(),
            json!({"v":2,"type":"message","role":"tool",
                   "content_v2":[{"type":"tool_result",
                                  "text":"Error: invalid input: unexpected end of JSON input",
                                  "tool_call_id":"call_1"}],
                   "ts":2})
            .to_string(),
            json!({"v":2,"type":"message","role":"user",
                   "content_v2":[{"type":"text","text":"帮我搜索一下"}],
                   "ts":3})
            .to_string(),
            // 悬挂:有 tool_use 但整文件无对应 tool_result
            json!({"v":2,"type":"tool_execution_start","role":"assistant",
                   "content_v2":[{"type":"tool_use","tool_call_id":"call_2",
                                  "tool_name":"Read","input":"",
                                  "provider_call_id":"call_2"}],
                   "ts":4})
            .to_string(),
        ]
    }

    #[test]
    fn heal_normalizes_truncated_input_and_patches_dangling() {
        let d = tmp_dir("poison");
        let p = d.join("messages.jsonl");
        {
            let mut f = std::fs::File::create(&p).unwrap();
            for line in poison_lines() {
                f.write_all(line.as_bytes()).unwrap();
                f.write_all(b"\n").unwrap();
            }
        }
        let stats = heal_session_transcript(&p);
        assert!(stats.changed, "应写盘");
        assert_eq!(stats.normalized_inputs, 2, "call_1 截断 + call_2 空串");
        assert_eq!(stats.patched_results, 1, "call_2 悬挂");

        // 验证落盘内容
        let content = std::fs::read_to_string(&p).unwrap();
        let lines: Vec<Value> = content
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect();
        // call_1 的 input 已归一化为 {}
        let call1 = lines.iter().find(|v| {
            v.get("content_v2")
                .and_then(Value::as_array)
                .and_then(|a| a.iter().find(|b| b.get("tool_call_id").and_then(Value::as_str) == Some("call_1")))
                .is_some()
        });
        assert!(call1.is_some(), "call_1 行应存在");
        let blocks = call1.unwrap().get("content_v2").unwrap();
        let tool_block = blocks.as_array().unwrap()[0].clone();
        assert_eq!(tool_block["input"], json!({}), "截断 input 归一化为 {{}}");

        // call_2 补了 tool_result
        let has_call2_result = lines.iter().any(|v| {
            v.get("role").and_then(Value::as_str) == Some("tool")
                && v.get("content_v2")
                    .and_then(Value::as_array)
                    .is_some_and(|a| a.iter().any(|b| b.get("tool_call_id").and_then(Value::as_str) == Some("call_2")))
        });
        assert!(has_call2_result, "call_2 应补 tool_result");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn heal_is_idempotent() {
        let d = tmp_dir("idempotent");
        let p = d.join("messages.jsonl");
        {
            let mut f = std::fs::File::create(&p).unwrap();
            for line in poison_lines() {
                f.write_all(line.as_bytes()).unwrap();
                f.write_all(b"\n").unwrap();
            }
        }
        let s1 = heal_session_transcript(&p);
        assert!(s1.changed);
        let s2 = heal_session_transcript(&p);
        assert!(!s2.changed, "二次自愈不应再写盘");
        assert_eq!(s2.normalized_inputs, 0);
        assert_eq!(s2.patched_results, 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn heal_skips_missing_file() {
        let d = tmp_dir("missing");
        let p = d.join("messages.jsonl");
        let stats = heal_session_transcript(&p);
        assert!(!stats.changed);
        assert_eq!(stats.normalized_inputs, 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn heal_clean_file_is_noop() {
        let d = tmp_dir("clean");
        let p = d.join("messages.jsonl");
        {
            let mut f = std::fs::File::create(&p).unwrap();
            let clean = json!([
                {"v":2,"type":"message","role":"user",
                 "content_v2":[{"type":"text","text":"hi"}],"ts":1},
                {"v":2,"type":"tool_execution_start","role":"assistant",
                 "content_v2":[{"type":"tool_use","tool_call_id":"ok",
                                "tool_name":"Read","input":{"path":"a.rs"},
                                "provider_call_id":"ok"}],"ts":2},
                {"v":2,"type":"message","role":"tool",
                 "content_v2":[{"type":"tool_result","text":"ok","tool_call_id":"ok"}],"ts":3},
            ]);
            for item in clean.as_array().unwrap() {
                let s = item.to_string();
                f.write_all(s.as_bytes()).unwrap();
                f.write_all(b"\n").unwrap();
            }
        }
        let stats = heal_session_transcript(&p);
        assert!(!stats.changed, "干净文件不应写盘");
        assert_eq!(stats.normalized_inputs, 0);
        assert_eq!(stats.patched_results, 0);
        let _ = std::fs::remove_dir_all(&d);
    }
}
