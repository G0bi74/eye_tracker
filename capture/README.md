# What we found in C:\Program Files (x86)\Steam\steamapps\common\Beam Eye Tracker Demo\BeamEyeTracker.exe

BeamEyeTracker.exe is a program for Windows, built for x86_64 (64-bit). It looks like it was made with Embedded Python. It appears to be packed or protected (Compressed or encrypted code), so most of its real code is hidden until it runs. Its internal names were removed (stripped), so most functions will have generated names.

Evidence ev_dde164aad16b80aadc9d05310f27a0115ce9089758ea64f2550006558ee5d295.

```json
{
  "architecture": "x86_64",
  "bits": 64,
  "dotnet_arch": null,
  "entry_point": "0x145055310",
  "format": "pe",
  "format_name": "PE (Windows)",
  "kind": "executable",
  "libraries": [
    "KERNEL32.dll",
    "VCRUNTIME140.dll",
    "api-ms-win-crt-convert-l1-1-0.dll",
    "api-ms-win-crt-heap-l1-1-0.dll",
    "api-ms-win-crt-locale-l1-1-0.dll",
    "api-ms-win-crt-math-l1-1-0.dll",
    "api-ms-win-crt-runtime-l1-1-0.dll",
    "api-ms-win-crt-stdio-l1-1-0.dll",
    "api-ms-win-crt-string-l1-1-0.dll",
    "python312.dll"
  ],
  "next_steps": [
    {
      "tool": "core_overview_show",
      "why": "check section entropy; packed code must be unpacked (run in a sandbox) before static analysis helps"
    },
    {
      "tool": "native_functions_list",
      "why": "every function we found"
    },
    {
      "tool": "native_strings_find",
      "why": "find text the program shows or uses"
    },
    {
      "tool": "native_function_study",
      "why": "a full dossier on one function (start with main or the entry point)"
    },
    {
      "tool": "core_feature_find",
      "why": "follow a word you see in the app to the code behind it"
    },
    {
      "tool": "native_pe_resources_list",
      "why": "icons, version information and the manifest"
    }
  ],
  "operating_system": "Windows",
  "plain_english": "BeamEyeTracker.exe is a program for Windows, built for x86_64 (64-bit). It looks like it was made with Embedded Python. It appears to be packed or protected (Compressed or encrypted code), so most of its real code is hidden until it runs. Its internal names were removed (stripped), so most functions will have generated names.",
  "recommended_toolsets": [
    "core",
    "native",
    "formats"
  ],
  "stripped": true,
  "symbol_table_stripped": true,
  "toolchain_hints": [
    {
      "category": "runtime",
      "evidence": "Python runtime import",
      "id": "python",
      "label": "Embedded Python",
      "strength": "weak"
    },
    {
      "category": "compiler",
      "evidence": "Rich header",
      "id": "msvc",
      "label": "Microsoft Visual C++ toolchain",
      "strength": "strong"
    },
    {
      "category": "packer",
      "evidence": "section .bind has entropy 7.96 bits/byte",
      "id": "high_entropy",
      "label": "Compressed or encrypted code",
      "strength": "weak"
    }
  ]
}
```

## Ghidra

Deep mode: Ghidra has analysed C:\Program Files (x86)\Steam\steamapps\common\Beam Eye Tracker Demo\BeamEyeTracker.exe (0 min), so decompiling it is quick.
