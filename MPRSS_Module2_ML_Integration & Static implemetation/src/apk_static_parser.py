"""
MPRSS APK Static Parser - Module 2 (real APK input)
Opens a real .apk file with androguard (lightweight APK + per-DEX parsing,
avoiding full AnalyzeAPK xref graphs that can MemoryError on large multi-DEX
apps) and extracts:
  1. The 215 Drebin feature names used to train permission_risk_rf.pkl
  2. High-precision modern capability risk pillars (for modern Android Studio /
     androidx malware whose bundled libraries dilute 2012 Drebin RF scores)
"""

import gc
import json
import logging
import re
import sys

from androguard.core.apk import APK
from androguard.core.dex import DEX
from loguru import logger

logger.remove()
logger.add(sys.stderr, level="WARNING")
logging.getLogger("androguard").setLevel(logging.WARNING)


class APKStaticParser:
    """Parse a real .apk into Drebin-215 active_features plus capability risk signals."""

    _API_TAGGED_INTENTS = {"android.intent.action.SEND"}
    _API_TAGGED_PERMS = {"SET_ALARM", "ACCOUNT_MANAGER"}

    def __init__(self, feature_metadata_path="models/feature_columns.json"):
        with open(feature_metadata_path) as f:
            metadata = json.load(f)

        self.feature_columns = metadata["feature_columns"]
        self.feature_categories = metadata["feature_categories"]

        self.permission_features = [
            f for f, c in self.feature_categories.items() if c == "Manifest Permission"
        ]
        self.intent_features = [
            f for f, c in self.feature_categories.items() if c == "Intent"
        ]
        self.api_call_features = [
            f for f, c in self.feature_categories.items() if c == "API call signature"
        ]
        self.command_features = [
            f for f, c in self.feature_categories.items() if c == "Commands signature"
        ]

        # Word-boundary patterns for command keywords so 'mount' does not match 'amount'/'mounted'.
        self._command_patterns = {
            feat: (
                None
                if feat.startswith("/")
                else re.compile(rf"(?<![A-Za-z0-9_]){re.escape(feat)}(?![A-Za-z0-9_])")
            )
            for feat in self.command_features
        }

    @staticmethod
    def _add_class_and_method_tokens(tokens, raw_class_desc, method_name=None):
        """
        Emit all Drebin-215 token variants for a Dalvik class descriptor and optional method:
          - java.lang.Class, Ljava.lang.Class, Class
          - java.lang.Class.forName, Ljava.lang.Class.forName, Class.forName, Class.init, forName
        """
        cls_dot = raw_class_desc.strip()
        if cls_dot.startswith("L"):
            cls_dot = cls_dot[1:]
        if cls_dot.endswith(";"):
            cls_dot = cls_dot[:-1]
        cls_dot = cls_dot.replace("/", ".")
        if not cls_dot:
            return

        short_cls = cls_dot.rsplit(".", 1)[-1]
        tokens.add(cls_dot)
        tokens.add(f"L{cls_dot}")
        tokens.add(short_cls)
        if "$" in short_cls:
            tokens.add(short_cls.rsplit("$", 1)[-1])

        if method_name:
            norm_m = "init" if method_name == "<init>" else method_name
            tokens.add(method_name)
            tokens.add(norm_m)
            tokens.add(f"{cls_dot}.{method_name}")
            tokens.add(f"{cls_dot}.{norm_m}")
            tokens.add(f"L{cls_dot}.{method_name}")
            tokens.add(f"L{cls_dot}.{norm_m}")
            tokens.add(f"{short_cls}.{method_name}")
            tokens.add(f"{short_cls}.{norm_m}")

    @staticmethod
    def _assess_capabilities(apk_obj, perms, method_tokens):
        """
        Evaluate general high-risk Android capability combinations that 2012 Drebin-215
        misses when modern apps bundle androidx/kotlin support libraries.
        Returns {'capability_score': int (0-100), 'triggers': list[dict]}.
        """
        has_sms_or_calllog = bool(
            perms & {"READ_SMS", "RECEIVE_SMS", "SEND_SMS", "READ_CALL_LOG", "PROCESS_OUTGOING_CALLS"}
        )
        has_surveillance_sensors = bool(perms & {"CAMERA", "RECORD_AUDIO"}) and bool(
            perms & {"ACCESS_FINE_LOCATION", "ACCESS_COARSE_LOCATION", "READ_PHONE_STATE"}
        )
        has_shell_exec = ("ProcessBuilder" in method_tokens) or ("Runtime.exec" in method_tokens)
        has_dyn_dex = bool(
            {"DexClassLoader", "dalvik.system.InMemoryDexClassLoader"} & method_tokens
        )
        has_exec_or_dyn = has_shell_exec or has_dyn_dex
        has_raw_socket = ("INTERNET" in perms) and (
            "java.net.Socket" in method_tokens or "java.net.ServerSocket" in method_tokens
        )
        has_bg_components = (len(apk_obj.get_receivers()) > 0 or len(apk_obj.get_services()) > 0)
        has_boot = ("RECEIVE_BOOT_COMPLETED" in perms) and has_bg_components
        has_overlay = "SYSTEM_ALERT_WINDOW" in perms
        has_stealth_persistence = has_boot and has_overlay
        has_privileged_abuse = bool(
            perms & {"BIND_ACCESSIBILITY_SERVICE", "BIND_DEVICE_ADMIN"}
        ) and ("INTERNET" in perms) and (has_overlay or has_bg_components)

        triggers = []
        score = 0

        pillars = {
            "sensitive_comms_access": has_sms_or_calllog,
            "surveillance_sensors": has_surveillance_sensors,
            "shell_or_dynamic_code": has_exec_or_dyn,
            "raw_socket_c2_channel": has_raw_socket,
            "stealth_boot_overlay": has_stealth_persistence,
        }
        active_pillars = [k for k, v in pillars.items() if v]

        # Multi-pillar spyware/RAT profile requires sensitive comms OR dynamic code + persistence
        if has_sms_or_calllog and len(active_pillars) >= 3:
            if len(active_pillars) >= 5:
                score = max(score, 92)
            elif len(active_pillars) == 4:
                score = max(score, 78)
            else:
                score = max(score, 58)
            triggers.append({
                "rule": "Multi-pillar spyware/RAT capability profile",
                "pillars": active_pillars,
                "score": score,
            })

        if has_dyn_dex and ("INTERNET" in perms) and (has_sms_or_calllog or has_boot or has_overlay):
            s_dyn = 68
            score = max(score, s_dyn)
            triggers.append({
                "rule": "Dynamic DEX loading combined with network and persistence/SMS access",
                "pillars": ["dynamic_dex", "internet"] + ([p for p in ("sms", "boot", "overlay") if {"sms": has_sms_or_calllog, "boot": has_boot, "overlay": has_overlay}[p]]),
                "score": s_dyn,
            })

        if has_privileged_abuse:
            s_priv = 70
            score = max(score, s_priv)
            triggers.append({
                "rule": "Privileged Accessibility/Device-Admin abuse with network and overlay/background service",
                "pillars": ["accessibility_or_device_admin", "internet"],
                "score": s_priv,
            })

        return {
            "capability_score": score,
            "active_pillars": active_pillars,
            "triggers": triggers,
        }

    def parse(self, apk_path, verbose=True):
        """
        Analyze a real .apk file and return:
            {
                'active_features': [...],
                'breakdown': {category: [...]},
                'app_info': {...},
                'capability_analysis': {'capability_score': ..., 'triggers': [...]}
            }
        """
        if verbose:
            print(f"\n{'='*50}")
            print(f"Parsing APK: {apk_path}")
            print(f"{'='*50}")

        a = APK(apk_path)

        active_features = set()
        breakdown = {
            "Manifest Permission": [],
            "Intent": [],
            "API call signature": [],
            "Commands signature": [],
        }

        # --- 1. Manifest Permissions ---
        raw_perms = a.get_permissions()
        perm_short_names = {p.split(".")[-1] for p in raw_perms}
        for feat in self.permission_features:
            if feat in perm_short_names:
                active_features.add(feat)
                breakdown["Manifest Permission"].append(feat)

        # --- 2. Intents (actions declared in manifest / intent-filters) ---
        try:
            declared_actions = set(a.get_elements("action", "name"))
        except Exception:
            declared_actions = set()
        for feat in self.intent_features:
            if feat in declared_actions:
                active_features.add(feat)
                breakdown["Intent"].append(feat)

        # --- 3 & 4. Stream DEX files one at a time (low memory, avoids AnalyzeAPK MemoryError) ---
        method_tokens = set()
        remaining_cmds = set(self.command_features)
        found_send_str = False

        for dex_bytes in a.get_all_dex():
            dex = DEX(dex_bytes)
            for s in dex.get_strings():
                if not found_send_str and s == "android.intent.action.SEND":
                    found_send_str = True
                if remaining_cmds:
                    for feat in list(remaining_cmds):
                        pat = self._command_patterns[feat]
                        matched = (feat in s) if pat is None else bool(pat.search(s))
                        if matched:
                            active_features.add(feat)
                            breakdown["Commands signature"].append(feat)
                            remaining_cmds.remove(feat)

            for cls_def in dex.get_classes():
                self._add_class_and_method_tokens(method_tokens, cls_def.get_name())

            for m in dex.get_methods():
                self._add_class_and_method_tokens(
                    method_tokens, m.get_class_name(), m.get_name()
                )

            del dex
            gc.collect()

        for feat in self.api_call_features:
            if (
                feat in method_tokens
                or (feat in self._API_TAGGED_INTENTS and (feat in declared_actions or found_send_str))
                or (feat in self._API_TAGGED_PERMS and feat in perm_short_names)
            ):
                active_features.add(feat)
                breakdown["API call signature"].append(feat)

        capability_analysis = self._assess_capabilities(a, perm_short_names, method_tokens)

        result = {
            "active_features": sorted(active_features),
            "breakdown": breakdown,
            "capability_analysis": capability_analysis,
            "app_info": {
                "package_name": a.get_package(),
                "app_name": a.get_app_name(),
                "permissions_declared": len(raw_perms),
                "total_active_features": len(active_features),
            },
        }

        if verbose:
            print(f"Package:              {result['app_info']['package_name']}")
            print(f"Permissions declared: {result['app_info']['permissions_declared']}")
            print(
                f"Matched features:     {result['app_info']['total_active_features']} / {len(self.feature_columns)}"
            )
            for cat, feats in breakdown.items():
                print(f"  {cat}: {len(feats)}")
            print(f"Capability score:     {capability_analysis['capability_score']}/100")

        return result


if __name__ == "__main__":
    apk_path = sys.argv[1] if len(sys.argv) > 1 else "test_apks/sample.apk"
    parser = APKStaticParser("models/feature_columns.json")
    result = parser.parse(apk_path)
    print("\nActive features ready for API:")
    print(json.dumps(result["active_features"], indent=2))
