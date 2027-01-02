// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Cli.Shared;

internal static partial class Messages
{
    /// <summary>
    /// The Arabic catalog: each English message (as written at its call, placeholders included) and its translation.
    /// Translations start with an Arabic word where they can, so the line reads right to left as a whole; they carry
    /// no vowel marks (consoles draw combining marks poorly); command names, options, paths and units stay Latin.
    /// </summary>
    internal static readonly Dictionary<string, string> Arabic = new(StringComparer.Ordinal)
    {
        // idrak help: titles, groups and the common options.
        ["idrak: Idrak's command-line tool"] = "idrak: أداة سطر الأوامر لمكتبة إدراك",
        ["Usage: {0}"] = "الاستخدام: {0}",
        ["Aliases: {0}"] = "الأسماء المختصرة: {0}",
        ["Short forms: {0}"] = "الصيغ القصيرة: {0}",
        ["(The rest of this help is in English.)"] = "(بقية هذه المساعدة بالإنجليزية.)",
        ["Run 'idrak help COMMAND' (or 'idrak COMMAND --help') for a command's options; 'idrak help topics' for concept pages."] =
            "اكتب 'idrak help COMMAND' (أو 'idrak COMMAND --help') لعرض خيارات أمر، و'idrak help topics' لصفحات المفاهيم.",
        ["Other"] = "أخرى",
        ["Setup and health"] = "الإعداد والفحص",
        ["Run models"] = "تشغيل النماذج",
        ["Serve"] = "الخدمة عبر الشبكة",
        ["Models"] = "النماذج",
        ["Train"] = "التدريب",
        ["Cluster"] = "العنقود",
        ["Data"] = "البيانات",
        ["Retrieval"] = "الاسترجاع",
        ["Measure"] = "القياس",
        ["Design"] = "التصميم",
        ["Developers"] = "للمطورين",
        ["Voices"] = "الأصوات",
        ["Audio"] = "الصوت",
        ["Environment (idrak help env for all):"] = "متغيرات البيئة (اكتب idrak help env لعرضها كلها):",
        ["Every command"] = "كل الأوامر",
        [Help.CommonOptions] =
            "خيارات عامة:\n" +
            "  -d, --device NAME   الجهاز: cpu أو cuda:0 أو vulkan:1 أو hip:0 (الافتراضي: الجهاز الافتراضي)\n" +
            "  -P, --plugin PATH   تحميل مكتبة تسجل صيغا وعائلات نماذج وغير ذلك (يمكن تكراره)\n" +
            "  -j, --json          مخرجات تقرؤها البرامج (بالإنجليزية دائما)\n" +
            "  -q, --quiet         مخرجات أقل؛ و -v, --verbose: مخرجات أكثر وعمل المكتبة أثناء حدوثه (مرات قراءة الطلب،\n" +
            "                      وفك الترميز، واختيارات النوى المقيسة، والرجوع إلى المضيف؛ IDRAK_VERBOSE=1)\n" +
            "      --cache DIR     مجلد التخزين المؤقت (الافتراضي IDRAK_CACHE أو ~/.cache/idrak)\n" +
            "  -C, --config FILE   ملف الإعدادات (الافتراضي IDRAK_CONFIG أو ~/.idrak/config.json)\n" +
            "      --log FILE      كتابة كل سطر، ومعه السطور التفصيلية، إلى FILE أيضا\n" +
            "      @FILE           قراءة الوسائط من FILE، وسيط في كل سطر (@@text: النص @text كما هو)\n" +
            "  -O, --output FILE   كتابة المخرجات الرئيسية للأمر إلى FILE\n" +
            "      --format F      الصيغة: text أو json أو csv أو md (للجداول)\n" +
            "      --columns A,B   أعمدة الجدول هذه فقط وبهذا الترتيب (عنوان العمود أو بدايته أو رقمه)\n" +
            "      --color WHEN    الألوان: auto أو always أو never (و NO_COLOR يغلب)؛ --plain: بلا رموز Unicode ولا سطر تقدم\n" +
            "      --offline       استخدام المخزن فقط؛ وأي تنزيل خطأ\n" +
            "      --threads N     عدد خيوط المعالج؛ --seed N: بذرة واحدة لأخذ العينات والخلط والتهيئة\n" +
            "      --id-dtype T    نوع تخزين المعرفات والفهارس: auto (أصغر نوع يسعها) أو نوع صحيح مثل uint16 أو int32\n" +
            "                      (IDRAK_ID_DTYPE)\n" +
            "      --sum-dtype T   نوع الجمع في العمليات: auto (الأسرع ضمن IDRAK_SUM_TOLERANCE) أو نوع يذكره الجهاز\n" +
            "                      (IDRAK_SUM_DTYPE)\n" +
            "      --packed-cache X  on أو off أو مجلد: أوزان int8 و int4 تحفظ بين مرات التحميل وتقرأ بدل تكميمها من جديد\n" +
            "                      (الافتراضي on في مجلد التخزين المؤقت؛ IDRAK_PACKED_CACHE و IDRAK_PACKED_CACHE_DIR)\n" +
            "      --timeout D     التوقف بعد مدة (30s أو 5m أو 1h30m)\n" +
            "      --profile       تقرير بما استغرقه الأمر من وقت وذاكرة عند انتهائه (إلى مخرج الأخطاء؛ IDRAK_PROFILE_OUT: ملف)\n" +
            "      --lang L        لغة الرسائل: en أو ar (و \"lang\" في الإعدادات، IDRAK_LANG)؛ --lang-render auto أو visual أو logical\n" +
            "  -h, --help          هذه المساعدة؛ idrak -V, --version: الإصدارات؛ idrak help topics: صفحات المفاهيم\n",

        // Usage errors and questions.
        // What a command will write, checked before it works (CommandOutputs), and what a predict run cut off has kept.
        ["{0} needs a path to write to."] = "يحتاج {0} إلى مسار يكتب فيه.",
        ["{0} {1}: unknown output format; use {2}."] = "{0} {1}: صيغة إخراج غير معروفة؛ استخدم {2}.",
        ["{0} {1}: that is a folder; give the name of the file to write."] = "{0} {1}: هذا مجلد؛ اكتب اسم الملف المراد كتابته.",
        ["{0} {1}: that is a file; give a folder."] = "{0} {1}: هذا ملف؛ اكتب اسم مجلد.",
        ["{0} {1}: it cannot be written ({2})."] = "{0} {1}: لا تمكن الكتابة هنا ({2}).",
        ["{0} is a file, not a folder"] = "{0} ملف وليس مجلدا",
        ["{0} is not there"] = "{0} غير موجود",
        ["{0} {1}: it is not written packed; give a name without {2}."] = "{0} {1}: لا يكتب هذا الملف مضغوطا؛ اكتب اسما بلا {2}.",
        ["{0} {1}: it is not written as {2}; use {3}, or no packing."] = "{0} {1}: لا تكتب صيغة {2}؛ استخدم {3} أو بلا ضغط.",
        ["{0} is packed (gzip); unpack it first: its text is read from many places at once."] = "{0} مضغوط (gzip)؛ فك ضغطه أولا، فنصه يقرأ من مواضع كثيرة معا.",
        ["The first {0} of {1} answers are in {2}."] = "أول {0} من {1} إجابة موجودة في {2}.",
        ["The vectors of the first {0} of {1} texts are in {2}."] = "متجهات أول {0} من {1} نص موجودة في {2}.",
        ["None of the {0} images can be read: {1}"] = "لا تمكن قراءة أي من الصور وعددها {0}: {1}",
        ["{0} images could not be read and were left out:"] = "لم تمكن قراءة {0} صورة وتركت جانبا:",
        ["{0}: no row of {1} has the column '{2}' (columns: {3})."] = "{0}: لا يوجد في أي صف من {1} العمود '{2}' (الأعمدة: {3}).",
        ["The predictions of the first {0} of {1} images are in {2}."] = "تنبؤات أول {0} من {1} صورة موجودة في {2}.",
        ["'{0}' needs a subcommand: {1}."] = "الأمر '{0}' يحتاج إلى أمر فرعي: {1}.",
        ["Unknown command '{0}'. Run 'idrak help' for the commands."] = "أمر غير معروف '{0}'. اكتب 'idrak help' لعرض الأوامر.",
        ["idrak {0}: gave up after --timeout {1} ({2})"] = "توقف الأمر idrak {0} بعد انقضاء --timeout {1} ({2})",
        // A host that runs the commands in its own process (an app): what it does not allow, and its stop.
        ["idrak {0} is not available in {1}: {2}."] = "الأمر idrak {0} غير متاح في {1}: {2}.",
        ["idrak {0} is not available in {1}: {2}"] = "الأمر idrak {0} غير متاح في {1}: {2}",
        ["it starts other programs"] = "يشغل برامج أخرى",
        ["it opens a network listener (a server)"] = "يفتح منفذا للاستماع على الشبكة (خادم)",
        ["it reads the console's keyboard or standard input"] = "يقرأ من لوحة مفاتيح الطرفية أو من المدخل القياسي",
        ["no server is registered here"] = "لا خادم مسجلا هنا",
        ["idrak {0}: stopped"] = "أوقف الأمر idrak {0}",
        ["Unknown option {0}."] = "خيار غير معروف {0}.",
        ["{0} needs a value."] = "الخيار {0} يحتاج إلى قيمة.",
        ["{0} takes no value."] = "الخيار {0} لا يأخذ قيمة.",
        ["add --yes (-y) to go ahead, or --dry-run to see what would happen"] = "أضف --yes (-y) للمتابعة، أو --dry-run لمعرفة ما سيحدث",
        ["add --yes (-y) to go ahead"] = "أضف --yes (-y) للمتابعة",
        ["add {0}"] = "أضف {0}",
        ["'{0}' needs an answer, and there is no terminal to ask on{1}; {2}."] = "السؤال '{0}' يحتاج إلى جواب، ولا توجد طرفية لطرحه{1}؛ {2}.",
        ["yes"] = "نعم",
        ["no"] = "لا",
        ["Stopping (Ctrl+C again to end at once)..."] = "جار الإيقاف (اضغط Ctrl+C مرة أخرى للإنهاء فورا)...",

        // idrak devices.
        ["Device"] = "الجهاز",
        ["Backend"] = "الواجهة الخلفية",
        ["Name"] = "الاسم",
        ["Memory"] = "الذاكرة",
        ["CUs"] = "وحدات الحوسبة",
        ["Lanes"] = "المسارات",
        ["Width"] = "العرض",
        ["Matrix"] = "المصفوفات",
        ["In a plain run"] = "في التشغيل العادي",
        ["Note"] = "ملاحظة",
        ["cannot start: {0}"] = "تعذر التشغيل: {0}",
        ["kernels unavailable: {0}"] = "النوى غير متاحة: {0}",
        ["kernels unavailable: {0}; every operation runs on the host"] = "النوى غير متاحة: {0}؛ كل عملية تعمل على المضيف",
        ["install what it names, or run on another device"] = "ثبت ما يذكره، أو استخدم جهازا آخر",
        ["A device whose kernels are unavailable runs every operation through the host, copying its operands both ways: slower than the CPU alone."] =
            "الجهاز الذي نواه غير متاحة يشغل كل عملية عبر المضيف وينسخ معطياتها في الاتجاهين: أبطأ من المعالج وحده.",
        ["by name"] = "بالاسم",
        ["default device"] = "الجهاز الافتراضي",
        ["none found: {0}"] = "لم يعثر على شيء: {0}",

        // idrak doctor.
        ["ok"] = "سليم",
        ["info"] = "معلومة",
        ["warn"] = "تنبيه",
        ["FAIL"] = "فشل",
        ["fix: {0}"] = "الحل: {0}",
        ["why: {0}"] = "السبب: {0}",
        ["No command fixes what is left; see the fix lines above."] = "لا يوجد أمر يصلح ما تبقى؛ انظر سطور الحل أعلاه.",
        ["To fix:"] = "للإصلاح:",
        [" (safe: --fix --yes does it)"] = " (آمن: الأمر --fix --yes ينفذه)",
        ["Done: {0}"] = "تم: {0}",
        ["{0} check(s) failed, {1} warning(s)."] = "فشل من الفحوص: {0}، والتنبيهات: {1}.",
        ["Everything needed works; {0} warning(s)."] = "كل ما يلزم يعمل؛ والتنبيهات: {0}.",
        ["Everything works."] = "كل شيء يعمل.",
        [".NET runtime"] = "بيئة .NET",
        ["{0} ({1}) on {2}"] = "يعمل {0} ({1}) على {2}",
        ["install the .NET 10 runtime or SDK (dotnet --version prints 10.x)"] = "ثبت بيئة تشغيل .NET 10 أو حزمة SDK (يطبع dotnet --version الرقم 10.x)",
        ["Idrak is built for .NET 10; an older runtime cannot load it."] = "بنيت إدراك لـ .NET 10؛ ولا تستطيع بيئة أقدم تحميلها.",
        ["{0} logical processors, {1} float lanes per vector{2}, {3} memory for the process"] =
            "معالجات منطقية: {0}، ومسارات float في كل متجه: {1}{2}، وذاكرة للعملية: {3}",
        ["The CPU backend always works; its speed follows the vector width and the processor count."] =
            "واجهة المعالج المركزي تعمل دائما؛ وسرعتها تتبع عرض المتجه وعدد المعالجات.",
        ["{0} device(s) found"] = "عدد الأجهزة الموجودة: {0}",
        ["no devices found"] = "لم يعثر على أجهزة",
        ["Vulkan drivers"] = "مشغلات Vulkan",
        ["{0} driver file(s): {1}"] = "ملفات المشغلات ({0}): {1}",
        ["no Vulkan driver (ICD) files found"] = "لم يعثر على ملفات مشغلات Vulkan (ICD)",
        ["install the GPU's Vulkan driver (or a software one for tests); VK_ICD_FILENAMES can point at a driver file"] =
            "ثبت مشغل Vulkan لبطاقة الرسومات (أو مشغلا برمجيا للاختبارات)؛ ويمكن أن يشير VK_ICD_FILENAMES إلى ملف مشغل",
        ["The Vulkan loader reaches GPUs only through the driver (ICD) files it finds; without one there is no Vulkan device."] =
            "لا يصل محمل Vulkan إلى بطاقات الرسومات إلا عبر ملفات المشغلات (ICD) التي يجدها؛ وبدونها لا يوجد جهاز Vulkan.",
        ["install a GPU driver with CUDA support (only for GPUs that have it); the other backends work without it"] =
            "ثبت مشغل بطاقة رسومات يدعم CUDA (للبطاقات التي تدعمه فقط)؛ والواجهات الأخرى تعمل بدونه",
        ["install the Vulkan loader (libvulkan.so.1, vulkan-1.dll) and the GPU's Vulkan driver"] =
            "ثبت محمل Vulkan (libvulkan.so.1 أو vulkan-1.dll) ومشغل Vulkan لبطاقة الرسومات",
        ["install the AMD graphics driver (Windows) or ROCm's runtime (Linux; ROCM_PATH finds it)"] =
            "ثبت مشغل بطاقة الرسومات من AMD (على Windows) أو بيئة تشغيل ROCm (على Linux؛ ويجدها ROCM_PATH)",
        ["install what the {0} backend needs (see the plug-in that registers it)"] = "ثبت ما تحتاجه الواجهة {0} (انظر الإضافة التي تسجلها)",
        ["CUDA drives GPUs through their CUDA driver; without it those GPUs can still run through Vulkan."] =
            "تشغل CUDA بطاقات الرسومات عبر مشغل CUDA؛ وبدونه يمكن لهذه البطاقات أن تعمل عبر Vulkan.",
        ["Vulkan compute runs Idrak's generated kernels on most GPUs (and on phones); it needs the loader and a driver."] =
            "تشغل حوسبة Vulkan النوى التي تولدها إدراك على معظم بطاقات الرسومات (وعلى الهواتف)؛ وتحتاج إلى المحمل ومشغل.",
        ["HIP drives AMD GPUs through the graphics driver's runtime, with Idrak's own kernels (no SDK); without it those GPUs can still run through Vulkan."] =
            "تشغل HIP بطاقات AMD عبر بيئة تشغيل مشغل الرسومات، بنوى إدراك الخاصة (دون SDK)؛ وبدونها يمكن لهذه البطاقات أن تعمل عبر Vulkan.",
        ["A registered backend adds devices of its kind."] = "كل واجهة خلفية مسجلة تضيف أجهزة من نوعها.",
        [", or leave the backend out with {0}"] = "، أو استبعد الواجهة بالمتغير {0}",
        ["update the device's driver{0}"] = "حدث مشغل الجهاز{0}",
        ["A device that is found but cannot start fails every model placed on it."] = "الجهاز الموجود الذي يتعذر تشغيله يفشل معه كل نموذج يوضع عليه.",
        ["{0} compute units"] = "وحدات حوسبة: {0}",
        ["subgroup {0}"] = "المجموعة الفرعية: {0}",
        ["kernels width {0}"] = "عرض النوى: {0}",
        ["matrix units"] = "وحدات مصفوفات",
        ["no matrix units"] = "بلا وحدات مصفوفات",
        ["listed"] = "مدرج",
        ["by name only"] = "بالاسم فقط",
        ["Each device's limits (memory, subgroup size, matrix units) decide which kernels run and what models fit."] =
            "حدود كل جهاز (الذاكرة وحجم المجموعة الفرعية ووحدات المصفوفات) تحدد النوى التي تعمل والنماذج التي تتسع.",
        ["Commands run on the default device unless --device (or the config's \"device\") names another."] =
            "تعمل الأوامر على الجهاز الافتراضي ما لم يسم --device (أو \"device\" في الإعدادات) جهازا آخر.",
        ["cache"] = "التخزين المؤقت",
        ["not created yet"] = "لم ينشأ بعد",
        ["{0} is not writable: {1}"] = "لا يمكن الكتابة في {0}: {1}",
        ["choose another folder with --cache DIR or IDRAK_CACHE"] = "اختر مجلدا آخر بالخيار --cache DIR أو بالمتغير IDRAK_CACHE",
        ["disk space"] = "مساحة القرص",
        ["{0} free for the cache"] = "المساحة الحرة للتخزين المؤقت: {0}",
        ["free some space, or move the cache to a larger disk with --cache DIR or IDRAK_CACHE"] =
            "حرر بعض المساحة، أو انقل التخزين المؤقت إلى قرص أكبر بالخيار --cache DIR أو بالمتغير IDRAK_CACHE",
        ["Models take 0.5 to 20 GB each; a full disk stops downloads part way."] = "يأخذ كل نموذج من 0.5 إلى 20 GB؛ والقرص الممتلئ يوقف التنزيل في منتصفه.",
        ["unknown ({0})"] = "غير معروفة ({0})",
        ["Models take 0.5 to 20 GB each."] = "يأخذ كل نموذج من 0.5 إلى 20 GB.",
        ["Downloaded models, measured kernel choices and compiled kernels are kept in the cache folder."] =
            "تحفظ في مجلد التخزين المؤقت النماذج المنزلة واختيارات النوى المقيسة والنوى المترجمة.",
        ["no existing parent folder"] = "لا يوجد مجلد أب موجود",
        ["config"] = "الإعدادات",
        [" (profile {0})"] = " (الملف الشخصي {0})",
        ["none at {0} (defaults apply; idrak init writes one)"] = "لا يوجد ملف في {0} (تطبق القيم الافتراضية؛ والأمر idrak init يكتب ملفا)",
        ["environment"] = "البيئة",
        ["no Idrak variables set"] = "لم يعين أي متغير من متغيرات إدراك",
        ["set: {0} (idrak env shows them)"] = "المعينة: {0} (يعرضها idrak env)",
        ["Environment variables change devices, tuning and memory for every Idrak program; a forgotten one explains surprises."] =
            "متغيرات البيئة تغير الأجهزة والضبط والذاكرة لكل برامج إدراك؛ ومتغير منسي يفسر المفاجآت.",
        ["The config file gives defaults (device, cache, plug-ins, model aliases) for every command."] =
            "ملف الإعدادات يعطي القيم الافتراضية (الجهاز والتخزين المؤقت والإضافات وأسماء النماذج المختصرة) لكل الأوامر.",
        ["build Turnip with -Dfreedreno-kmds=kgsl and export VK_ICD_FILENAMES=<its icd.d/freedreno_icd*.json> (installation/android-termux.md, step 7)"] =
            "ابن Turnip بالخيار -Dfreedreno-kmds=kgsl ثم export VK_ICD_FILENAMES=<its icd.d/freedreno_icd*.json> (الملف installation/android-termux.md، الخطوة 7)",
        ["On the phone the Vulkan loader finds the GPU only through the Turnip driver file that VK_ICD_FILENAMES names."] =
            "على الهاتف لا يجد محمل Vulkan بطاقة الرسومات إلا عبر ملف مشغل Turnip الذي يسميه VK_ICD_FILENAMES.",
        ["not set"] = "غير معين",
        ["names missing file(s): {0}"] = "يسمي ملفات غير موجودة: {0}",
        ["The GPU driver reaches the phone's GPU through its kernel device node; without access there is no GPU."] =
            "يصل مشغل الرسومات إلى بطاقة الهاتف عبر ملف الجهاز في النواة؛ وبدون صلاحية الوصول لا توجد بطاقة رسومات.",
        ["not found"] = "غير موجود",
        ["run on the phone (Termux, with proot sharing /dev); ls -la /dev/kgsl-3d0 should list it"] =
            "شغل الأداة على الهاتف (في Termux مع proot يشارك /dev)؛ ويجب أن يعرضه ls -la /dev/kgsl-3d0",
        ["not readable and writable: {0}"] = "لا يمكن القراءة منه والكتابة فيه: {0}",
        ["give the user access to the device node (installation/android-termux.md)"] = "امنح المستخدم صلاحية الوصول إلى ملف الجهاز (installation/android-termux.md)",
        ["readable and writable"] = "قابل للقراءة والكتابة",
        ["export DOTNET_GCHeapHardLimit=0x100000000 (4 GiB)"] = "عين المتغير: export DOTNET_GCHeapHardLimit=0x100000000 (4 GiB)",
        ["Android's address space is too small for .NET's default heap reservation; without a limit dotnet fails at start."] =
            "مساحة العناوين في Android أصغر من حجز الذاكرة الافتراضي في .NET؛ وبدون حد يفشل dotnet عند البدء.",
        ["Downloads go through the proxy these variables name (read by .NET's HTTP client); a wrong one stops every download."] =
            "تمر التنزيلات عبر الوسيط الذي تسميه هذه المتغيرات (يقرؤها عميل HTTP في .NET)؛ والوسيط الخاطئ يوقف كل تنزيل.",
        ["proxy"] = "الوسيط",
        ["none set"] = "لم يعين شيء",
        ["set: {0}"] = "المعينة: {0}",
        ["reachability"] = "الوصول",
        ["not checked (--offline)"] = "لم يفحص (--offline)",
        ["With --offline nothing is downloaded."] = "مع --offline لا ينزل شيء.",
        ["model hub"] = "مستودع النماذج",
        ["Models and datasets download from the hub (HF_ENDPOINT names a mirror)."] = "تنزل النماذج ومجموعات البيانات من المستودع (ويسمي HF_ENDPOINT نسخة بديلة).",
        ["repository API"] = "واجهة المستودعات",
        ["github: data sources read repositories through this API (GITHUB_API_URL)."] = "مصادر البيانات github: تقرأ المستودعات عبر هذه الواجهة (GITHUB_API_URL).",
        ["package feed"] = "مصدر الحزم",
        ["idrak update and new projects read the package feed."] = "يقرأ الأمر idrak update والمشاريع الجديدة مصدر الحزم.",
        ["{0} answered {1} in {2} ms"] = "أجاب {0} بالرمز {1} خلال {2} ms",
        ["{0} did not answer: {1}"] = "لم يجب {0}: {1}",
        ["check the connection and the proxy (HTTPS_PROXY); local models and --offline still work"] =
            "افحص الاتصال والوسيط (HTTPS_PROXY)؛ والنماذج المحلية و --offline تعمل مع ذلك",
        ["tokens"] = "رموز الدخول",
        ["Hugging Face: {0}, GitHub: {1}, Kaggle: {2} (idrak login stores one)"] = "رموز الدخول لـ Hugging Face: {0}، و GitHub: {1}، و Kaggle: {2} (يحفظها idrak login)",
        ["Gated and private models, private repositories and Kaggle datasets need a token; public ones do not."] =
            "النماذج المقيدة والخاصة والمستودعات الخاصة ومجموعات بيانات Kaggle تحتاج إلى رمز دخول؛ والعامة لا تحتاج.",
        ["set"] = "معين",

        // idrak chat.
        ["Chatting with {0}. /help lists the commands, /exit ends."] = "محادثة مع {0}. الأمر /help يعرض الأوامر، و /exit ينهي.",
        ["Continuing {0} messages from {1}."] = "متابعة {0} رسالة من {1}.",
        ["(the model asked for tools; give them with --tools FILE.dll)"] = "(طلب النموذج أدوات؛ أعطها بالخيار --tools FILE.dll)",
        ["[stopped]"] = "[توقف]",
        ["Commands:"] = "الأوامر:",
        [Commands.Run.ChatSession.CommandHelp] =
            "  /help                 هذه الأوامر\n" +
            "  /system [TEXT]        عرض موجه النظام أو تعيينه (و /system none يزيله)\n" +
            "  /reset                البدء من جديد (يبقى موجه النظام)\n" +
            "  /save FILE            حفظ المحادثة (بصيغة JSON للمحادثات)؛ /load FILE: متابعة محادثة محفوظة\n" +
            "  /file FILE            إضافة محتوى ملف نصي إلى الرسالة التالية\n" +
            "  /document FILE [PAGES]  إضافة مستند (PDF) إلى الرسالة التالية، مثل /document report.pdf 1-3\n" +
            "  /image FILE           إضافة صورة إلى الرسالة التالية (لنموذج يقرأ الصور واللغة)؛ ومن المستند صور صفحاته\n" +
            "  /audio FILE           إضافة صوت إلى الرسالة التالية (لنموذج يسمع الصوت ويكتب اللغة)\n" +
            "  /stats                السرعة والرموز والسياق المستخدم والذاكرة\n" +
            "  /think on|off|default وضع التفكير\n" +
            "  /tools                الأدوات التي يمكن للنموذج استدعاؤها\n" +
            "  /set [NAME VALUE]     عرض الإعدادات أو تغييرها: temperature و top-k و top-p و max-tokens و seed و think\n" +
            "  /copy                 نسخ آخر إجابة (إلى الحافظة في الطرفيات التي تسمح بذلك)\n" +
            "  /retry                الإجابة عن آخر رسالة من جديد\n" +
            "  /exit                 إنهاء المحادثة (أو /quit أو Ctrl+D)\n",
        ["A message starting with / is sent as typed when it starts with //."] = "الرسالة التي تبدأ بالرمز / ترسل كما كتبت إذا بدأت بالرمز //.",
        ["System prompt: {0}"] = "موجه النظام: {0}",
        ["No system prompt (set one with /system TEXT)."] = "لا يوجد موجه نظام (عينه بالأمر /system TEXT).",
        ["System prompt removed."] = "أزيل موجه النظام.",
        ["System prompt set."] = "عين موجه النظام.",
        ["Conversation cleared."] = "مسحت المحادثة.",
        ["Saved {0} messages to {1}."] = "حفظت {0} رسالة في {1}.",
        ["No file {0}."] = "لا يوجد ملف {0}.",
        ["Loaded {0} messages from {1}."] = "حملت {0} رسالة من {1}.",
        ["{0} will be sent with the next message."] = "سيرسل الملف {0} مع الرسالة التالية.",
        ["{0} will be sent with the next message (its pages: {1} of {2})."] = "سيرسل المستند {0} مع الرسالة التالية (صفحاته: {1} من {2}).",
        ["The message was not sent and its documents were taken off; add them again with fewer pages: /document FILE 1-3"] = "لم ترسل الرسالة وأزيلت مستنداتها؛ أضفها من جديد بصفحات أقل: /document FILE 1-3",
        ["{0} needs a file name, e.g. {0} talk.json"] = "الأمر {0} يحتاج إلى اسم ملف، مثل {0} talk.json",
        ["Reasoning: {0}."] = "التفكير: {0}.",
        ["No tools; give an assembly with --tools FILE.dll."] = "لا توجد أدوات؛ أعط مكتبة بالخيار --tools FILE.dll.",
        ["/set {0} needs a value, e.g. /set temperature 0.7"] = "الأمر /set {0} يحتاج إلى قيمة، مثل /set temperature 0.7",
        ["Nothing to retry yet."] = "لا يوجد ما يعاد بعد.",
        ["Unknown command {0}; /help lists them."] = "أمر غير معروف {0}؛ والأمر /help يعرض الأوامر.",
        ["No answer to copy yet."] = "لا توجد إجابة لنسخها بعد.",
        ["Copied the last answer ({0} characters) to the clipboard."] = "نسخت آخر إجابة ({0} حرفا) إلى الحافظة.",
        ["Model     {0}"] = "النموذج   {0}",
        ["Last      {0} tokens at {1:F1} tokens/s; prompt {2} tokens in {3:F2} s"] = "الأخيرة   {0} رمزا بسرعة {1:F1} tokens/s؛ والموجه {2} رمزا في {3:F2} s",
        ["Context   {0} of {1} tokens used"] = "السياق    استخدم {0} من {1} رمزا",
        ["Session   {0} answers, {1} tokens, {2:F1} tokens/s on average, {3} messages"] = "الجلسة    {0} إجابة، و {1} رمزا، بمتوسط {2:F1} tokens/s، و {3} رسالة",
        ["Memory    process {0} MiB, managed {1} MiB"] = "الذاكرة   العملية {0} MiB، والمدارة {1} MiB",

        // Command summaries (idrak help, idrak help COMMAND).
        ["Datasets: show, download, build, preview, stats, convert, split, mix, text, fonts, synth, audio, mel, code"] =
            "مجموعات البيانات: عرض وتنزيل وبناء (ومعاينة وإحصاءات وتحويل وتقسيم ومزج ونص عشوائي وفحص خطوط وصفحات مصطنعة وصوت وسمات mel وشيفرة)",
        ["Turn a code repository into pretraining rows and proven coding tasks (task families, a manifest)"] =
            "تحويل مستودع شيفرة إلى صفوف للتدريب المسبق ومهام برمجية مثبتة (عائلات مهام وملف manifest)",
        ["Convert, resample and split sound files into a folder of WAV files with a manifest.jsonl"] =
            "تحويل ملفات صوت وإعادة أخذ عيناتها وتقطيعها إلى مجلد ملفات WAV مع ملف manifest.jsonl",
        ["Log-mel features of sound files as .npy (a model's input features), with the options used"] =
            "سمات log-mel لملفات صوت بصيغة .npy (سمات مدخل النموذج)، مع الخيارات المستخدمة",
        ["Text to speech with a text-to-speech model, in its own voice, a speaker or an installed voice"] =
            "تحويل نص إلى كلام بنموذج نطق، بصوته أو بمتحدث منه أو بصوت مثبت",
        ["Speech to text with a speech recognition model, as text, JSON or subtitles (SRT, WebVTT)"] =
            "تحويل الكلام إلى نص بنموذج تعرف على الكلام، نصا أو JSON أو ترجمة مرئية (SRT و WebVTT)",
        ["Install a person's voice from a few clips of them, with their consent, for idrak speak --voice"] =
            "تثبيت صوت شخص من مقاطع قليلة له، بموافقته، للأمر idrak speak --voice",
        ["The installed voices: kind, languages, clips and the converter they were made with"] = "الأصوات المثبتة: النوع واللغات والمقاطع والمحول الذي صنعت به",
        ["One installed voice: its consent, clips and their agreement, converter and folder"] = "صوت مثبت واحد: الموافقة والمقاطع وتوافقها والمحول والمجلد",
        ["Remove an installed voice (its folder: manifest, embedding and kept clips)"] = "إزالة صوت مثبت (مجلده: البيان والتضمين والمقاطع المحفوظة)",
        ["Write an installed voice to a zip (manifest, consent, embedding) for idrak voice import"] =
            "كتابة صوت مثبت في ملف zip (البيان والموافقة والتضمين) للأمر idrak voice import",
        ["Train a voice on a person's recordings (fine-tune a synthesizer, with their consent) and install it"] =
            "تدريب صوت على تسجيلات شخص (ضبط نموذج نطق، بموافقته) وتثبيته",
        ["Run a sound file through an audio pipeline (filters, dynamics, noise) and write the result"] =
            "تمرير ملف صوت في سلسلة معالجة صوتية (مرشحات وتحكم في المستوى وإزالة ضوضاء) وكتابة الناتج",
        ["The audio processors a pipeline can name: live or whole recording, and their options"] =
            "معالجات الصوت التي تسميها سلسلة المعالجة: حية أو للتسجيل كله، وخياراتها",
        // idrak voice add --reference, speak --list-voices and transcribe --word-times.
        ["--reference installs a voice the synthesizer speaks in itself: leave out --converter (--encoder gives a speaker encoder)."] =
            "الخيار --reference يثبت صوتا ينطق به النموذج نفسه: احذف --converter (والخيار --encoder يعطي مرمز المتحدث).",
        ["--encoder makes the embedding of a --reference voice: give --reference, or --converter for a voice the speech is converted to."] =
            "الخيار --encoder يصنع تضمين صوت مرجعي: أضف --reference، أو استخدم --converter لصوت يحول الكلام إليه.",
        ["A --reference voice is its clips: give --keep-clips to keep them (they are the person's recordings), or --encoder DIR for a model that takes an embedding."] =
            "الصوت المرجعي هو مقاطعه: أضف --keep-clips لحفظها (وهي تسجيلات الشخص)، أو --encoder DIR لنموذج يأخذ تضمينا.",
        ["Voice store '{0}' keeps no voices of kind {1}."] = "مخزن الأصوات '{0}' لا يحفظ أصواتا من نوع {1}.",
        ["Give --transcript or --transcript-files, not both."] = "أعط --transcript أو --transcript-files، لا كليهما.",
        ["There is no transcript {0} beside its clip."] = "لا يوجد نص {0} بجانب مقطعه.",
        ["{0} clip(s) and {1} --transcript: give one for each clip, in their order."] = "عدد المقاطع {0} وعدد --transcript {1}: أعط نصا لكل مقطع بترتيبها.",
        ["handed to the synthesizer while it speaks: its clips are kept"] = "يعطى للنموذج أثناء النطق: مقاطعه محفوظة",
        ["handed to the synthesizer while it speaks, as an embedding: its clips are not kept"] = "يعطى للنموذج أثناء النطق تضمينا: مقاطعه غير محفوظة",
        ["takes: {0}"] = "يقبل: {0}",
        ["speaks in a voice it is given (idrak voice add --reference): {0}"] = "ينطق بصوت يعطى له (idrak voice add --reference): {0}",
        ["a clip"] = "مقطع",
        ["a clip with its transcript"] = "مقطع مع نصه",
        ["an embedding of the encoder {0}"] = "تضمين من المرمز {0}",
        ["--cue-words, --cue-characters and --cue-seconds cut subtitles: give --format srt or vtt."] =
            "الخيارات --cue-words و --cue-characters و --cue-seconds تقطع الترجمة المصاحبة: أعط --format srt أو vtt.",
        ["--live times its segments, not their words: leave out --word-times and the --cue options."] =
            "الخيار --live يعطي أوقات المقاطع لا الكلمات: احذف --word-times وخيارات --cue.",
        ["Install a voice from a zip idrak voice export wrote, or from a voice folder"] = "تثبيت صوت من ملف zip كتبه idrak voice export، أو من مجلد صوت",
        ["Download a voice folder published on the Hugging Face hub and install it"] = "تنزيل مجلد صوت منشور على Hugging Face وتثبيته",
        ["First rows, columns and their types of a data file (Parquet, JSON Lines, CSV)"] = "أول صفوف ملف بيانات وأعمدته وأنواعها (Parquet و JSON Lines و CSV)",
        ["Check rows against the shape a command expects (chat, preference or table), with the first bad rows"] =
            "فحص الصفوف مقابل الشكل الذي يتوقعه أمر (محادثة أو تفضيل أو جدول)، مع أول الصفوف الخاطئة",
        ["Row lengths in characters, words and tokens, a length histogram, and the rows over a context length"] =
            "أطوال الصفوف بالحروف والكلمات والرموز، ومدرج للأطوال، والصفوف التي تتجاوز طول سياق",
        ["Convert rows between CSV, JSON Lines and JSON (Parquet is read), and chat layouts to chat rows"] =
            "تحويل الصفوف بين CSV و JSON Lines و JSON (وقراءة Parquet)، وتخطيطات المحادثة إلى صفوف محادثة",
        ["Remove duplicate rows (exact, or near: text compared without case, spacing and punctuation)"] =
            "إزالة الصفوف المكررة (المتطابقة، أو المتقاربة: نص يقارن دون حالة الأحرف والمسافات وعلامات الترقيم)",
        ["Split rows into train, validation and test files with a seed (stratified by a column with -t)"] =
            "تقسيم الصفوف إلى ملفات تدريب وتحقق واختبار ببذرة (مع طبقات حسب عمود بالخيار -t)",
        ["A random (or, with -t, stratified) sample of rows"] = "عينة عشوائية من الصفوف (أو عينة طبقية بالخيار -t)",
        ["Assemble a training set from several sources with weights (a dataset recipe)"] = "تجميع مجموعة تدريب من عدة مصادر بأوزان (وصفة مجموعة بيانات)",
        ["Check fonts for drawing pages: characters, layout features, and shaping against HarfBuzz"] = "فحص الخطوط لرسم الصفحات: المحارف وميزات التخطيط والتشكيل مقارنة مع HarfBuzz",
        ["The blank sheet to write a font on by hand: a cell for each character, as a PDF or page images"] =
            "ورقة فارغة لكتابة خط باليد: خانة لكل محرف، ملف PDF أو صور صفحات",
        ["Make a font of handwriting or print: a filled sheet (data font-sheet), or scans with their text"] =
            "صنع خط من الكتابة باليد أو من الطباعة: ورقة مملوءة (data font-sheet) أو صفحات ممسوحة مع نصها",
        // idrak data font-complete, and data fonts by character set.
        ["Give fonts the characters they lack, in their own look, and report how each was made"] = "إكمال الخطوط بالمحارف التي تنقصها على هيئتها نفسها، مع تقرير يبين كيف صنع كل محرف",
        ["{0} is for completing fonts: give {1} too."] = "الخيار {0} لإكمال الخطوط: أضف {1} أيضا.",
        ["{0} characters no font has were made to look like the fonts: {1}"] = "صنعت {0} من الأحرف التي لا يحويها أي خط على شكل الخطوط: {1}",
        ["{0} of them were made without a font to match, since the fonts may not be changed: {1}"] = "منها {0} صنعت دون خط تشبهه، لأن الخطوط لا يجوز تغييرها: {1}",
        ["The donor font {0} is not there."] = "الخط المانح {0} غير موجود.",
        ["No font was read from the donor {0}."] = "لم يقرأ أي خط من المانح {0}.",
        ["Set"] = "المجموعة",
        ["Characters"] = "المحارف",
        ["Cells"] = "الخانات",
        ["Holds"] = "المحتوى",
        ["Give the fonts to complete: font files or a folder."] = "حدد الخطوط المطلوب إكمالها: ملفات خطوط أو مجلد.",
        ["No font ({0}) in {1}."] = "لا يوجد خط ({0}) في {1}.",
        ["{0}: not read: {1}"] = "{0}: لم يقرأ: {1}",
        ["--proof {0} is one picture and there are {1} fonts: give a folder."] = "الخيار --proof {0} صورة واحدة وعدد الخطوط {1}: حدد مجلدا.",
        ["completing {0}"] = "إكمال {0}",
        ["{0}: not completed: {1}"] = "{0}: لم يكتمل: {1}",
        ["report: {0}"] = "التقرير: {0}",
        ["{0} holds no character."] = "لا يحتوي {0} على أي محرف.",
        ["--out {0} is one file and there are {1} fonts: give a folder."] = "الخيار --out {0} ملف واحد وعدد الخطوط {1}: حدد مجلدا.",
        ["--styles writes fonts: say where with --out."] = "الخيار --styles يكتب خطوطا: حدد المكان بالخيار --out.",
        ["--styles takes bold, italic and bold-italic, not '{0}'."] = "الخيار --styles يقبل bold وitalic وbold-italic، وليس '{0}'.",
        ["{0} takes a number, not '{1}'."] = "الخيار {0} يقبل عددا، وليس '{1}'.",
        ["--out {0}: no font writer writes {1} (written: {2}); a folder has no extension."] = "الخيار --out {0}: لا يوجد كاتب خطوط يكتب {1} (المتاح: {2})؛ واسم المجلد بلا امتداد.",
        ["{0} is the font being completed: write the completed one elsewhere."] = "الملف {0} هو الخط الجاري إكماله: اكتب الخط المكتمل في مكان آخر.",
        ["--proof-text-sizes takes numbers between commas, not '{0}'."] = "الخيار --proof-text-sizes يقبل أرقاما بينها فواصل، لا '{0}'.",
        ["{0}: {1} {2}, {3} glyphs and {4} added in {5} s"] = "{0}: {1} {2}، عدد الأشكال {3} وأضيف {4} في {5} ثانية",
        ["everything wanted"] = "كل المطلوب",
        ["There"] = "موجود",
        ["Found"] = "عثر عليه",
        ["Blank"] = "بلا حبر",
        ["Composed"] = "مركب",
        ["Taken"] = "مأخوذ",
        ["Drawn"] = "مرسوم",
        ["Left out"] = "متروك",
        ["Character"] = "المحرف",
        ["Way"] = "الطريقة",
        ["How"] = "الكيفية",
        ["  left out: {0} {1}: {2}"] = "  متروك: {0} {1}: {2}",
        ["  and more left out: --detail lists them all"] = "  وغيرها متروك: الخيار --detail يعرضها كلها",
        ["  layout: {0} joining forms, {1} ligatures, {2} places for marks on letters, {3} for marks on marks"] = "  التخطيط: {0} من أشكال الوصل، و{1} من الأحرف المركبة، و{2} من مواضع العلامات على الأحرف، و{3} من مواضع العلامات على العلامات",
        ["  written: {0} ({1} bytes)"] = "  كتب في: {0} (بالبايت: {1})",
        ["  picture: {0}"] = "  الصورة: {0}",
        ["    has whole: {0}"] = "    كاملة فيه: {0}",
        ["    lacks some: {0}"] = "    ينقصه بعض: {0}",
        ["    lacks all of: {0}"] = "    ينقصه كل: {0}",
        ["Remove text, drawings and image pixels under areas of a PDF for real, saved as a clean rewrite"] =
            "حذف النص والرسوم وبكسلات الصور تحت مناطق من ملف PDF حذفا فعليا، وحفظه ملفا نظيفا معادة كتابته",
        ["List the fonts of a PDF, and write its embedded ones as font files with their characters"] =
            "عرض خطوط ملف PDF، وكتابة خطوطه المضمنة ملفات خطوط بالمحارف التي يعطيها المستند لها",
        ["Statistics of real pages: fonts, layout, shapes, scan looks; to draw pages like them and compare"] = "إحصاءات صفحات حقيقية: الخطوط والتخطيط والأشكال وهيئة المسح، لرسم صفحات مثلها وللمقارنة",
        ["How much of these pages is not like those of {0}:"] = "كم من هذه الصفحات لا يشبه صفحات {0}:",
        ["kinds of pages"] = "أنواع الصفحات",
        ["what goes together on a page"] = "ما يجتمع في الصفحة الواحدة",
        ["Measure"] = "القياس",
        ["Not alike"] = "غير متشابه",
        ["Most of all"] = "أكثره في",
        ["The most different:"] = "الأكثر اختلافا:",
        ["not measured here: {0}"] = "لم يقس هنا: {0}",
        ["not in {0}: {1}"] = "ليس في {0}: {1}",
        ["known on one side only, so not compared: {0}"] = "معروف في أحد الجانبين فقط فلم يقارن: {0}",
        ["over all: {0} not alike (0%: the same, 100%: nothing alike)"] = "إجمالا: {0} غير متشابه (0%: متطابق، 100%: لا شيء متشابه)",
        ["nothing could be compared"] = "لا شيء يمكن مقارنته",
        ["how many a page"] = "العدد في الصفحة",
        ["{0} {1} here, {2} there"] = "{0}: هنا {1} وهناك {2}",
        ["{0} here, {1} there"] = "هنا {0} وهناك {1}",
        ["pages like those of {0}: {1} kept whole, for {2} measured"] = "صفحات مثل صفحات {0}: {1} محفوظة كاملة عن {2} مقيسة",
        ["not in {0}: {1}; that part is drawn as without --like"] = "ليس في {0}: {1}؛ يرسم هذا الجزء كما لو لم يعط --like",
        ["not registered here, so left aside: {0}"] = "غير مسجل هنا فترك: {0}",
        ["fonts named that are not in {0}, each drawn in the one most like it ({1} of the text):"] = "خطوط مذكورة ليست في {0}، يرسم كل منها بأقرب خط إليه ({1} من النص):",
        ["not told from the measured pages, so these pages do not have it (the measured ones may), and on how many of them:"] = "لم يعرف من الصفحات المقيسة فلا تحمله هذه الصفحات (وقد تحمله المقيسة)، ونسبة الصفحات:",
        ["no shapes in {0}: these pages have none (no rule, table, emblem or stamp)"] = "لا أشكال في {0}: فلا أشكال في هذه الصفحات (لا خط ولا جدول ولا شعار ولا ختم)",
        ["each record's text stays whole on its page, so how full a page is follows from it (--flow)"] = "نص كل سجل يبقى كاملا في صفحته، فامتلاء الصفحة يتبعه (--flow)",
        ["on the measured pages, and not drawn yet: {0}"] = "في الصفحات المقيسة ولا يرسم بعد: {0}",
        ["pages of no known font, {0} of the text: drawn in any of the fonts"] = "صفحات لا يعرف خطها، {0} من النص: ترسم بأي من الخطوط",
        ["  and {0} more"] = "  و{0} غيرها",
        ["Give the pages to measure: PDFs, images or folders of them."] = "اكتب الصفحات المطلوب قياسها: ملفات PDF أو صور أو مجلدات منها.",
        ["counting pages"] = "عد الصفحات",
        ["measuring pages"] = "قياس الصفحات",
        ["settings"] = "الإعدادات",
        ["sets of drawn pages"] = "يضبط من الصفحات المرسومة",
        ["Column"] = "العمود",
        ["Unit"] = "الوحدة",
        ["What it says"] = "ما يقوله",
        ["What was found"] = "ما وجد",
        ["Not known"] = "غير معروف",
        ["{0} pages, {1} {2}"] = "الصفحات: {0}، العدد: {1} ({2})",
        ["{0} not known on {1} of {2} pages ({3}): {4}"] = "{0} غير معروف في {1} من {2} صفحة ({3}): {4}",
        ["--detector is for the page measure {0}, which is not registered here (registered: {1}); a package that registers it has to be loaded."] =
            "الخيار --detector للقياس {0}، وهو غير مسجل هنا (المسجل: {1})؛ يلزم تحميل حزمة تسجله.",
        ["left out: {0} ({1})"] = "متروك: {0} ({1})",
        ["{0} pages of {1} in {2} files measured in {3} s; {4} kinds of pages, {5} pages kept whole"] =
            "قيست {0} من {1} صفحة في {2} من الملفات خلال {3} ث؛ أنواع الصفحات: {4}، والصفحات المحفوظة كاملة: {5}",
        ["{0} more"] = "و{0} غيرها",
        ["{0} in the middle, most {1} to {2}, all {3} to {4}: {5}"] = "الأوسط {0}، ومعظمها من {1} إلى {2}، وكلها من {3} إلى {4}: {5}",
        ["Give the PDF whose fonts are listed."] = "اكتب اسم ملف PDF المطلوب عرض خطوطه.",
        ["{0} is not there."] = "الملف {0} غير موجود.",
        ["looking for fonts in {0}"] = "البحث عن الخطوط في {0}",
        ["writing fonts to {0}"] = "كتابة الخطوط في {0}",
        ["not embedded"] = "غير مضمن",
        ["embedded"] = "مضمن",
        ["embedded, not read: {0}"] = "مضمن ولم يقرأ: {0}",
        ["{0} characters"] = "المحارف: {0}",
        ["{0} damaged glyphs left empty"] = "أشكال تالفة تركت فارغة: {0}",
        ["written to {0}"] = "كتب في {0}",
        ["not written: {0}"] = "لم يكتب: {0}",
        ["its glyphs are drawings, not outlines"] = "أشكاله رسوم وليست حدودا",
        ["the document gives none of its glyphs a character"] = "المستند لا يعطي محرفا لأي من أشكاله",
        ["its licence bits (fsType {0}) do not let it be taken out of the document; with the right to it, give --with-rights"] =
            "رخصته (fsType {0}) لا تسمح بإخراجه من المستند؛ إن كان لك الحق فيه فاكتب --with-rights",
        ["it states no licence bits: see that you may use it"] = "لا يذكر رخصة: تأكد أن لك حق استخدامه",
        ["No font in {0}."] = "لا يوجد خط في {0}.",
        ["{0} fonts, {1} embedded, {2} written to {3}"] = "الخطوط: {0}، المضمن منها: {1}، والمكتوب: {2} في {3}",
        ["{0} fonts, {1} embedded; give -o FOLDER to write them as font files"] = "الخطوط: {0}، المضمن منها: {1}؛ اكتب -o FOLDER لكتابتها ملفات خطوط",
        ["Random text in a language (pages, lines or words) to draw training pages from"] = "نص عشوائي بلغة ما (صفحات أو أسطر أو كلمات) لرسم صفحات تدريب منه",
        ["Learn a tokenizer from text files, for a model made from scratch"] = "تعلم مقسم رموز من ملفات نصية لنموذج يبنى من الصفر",
        ["Encode text files into a token file for pretraining (each document's ids, then a separator)"] = "ترميز ملفات نصية إلى ملف رموز للتدريب المسبق (رموز كل مستند ثم فاصل)",
        ["Make a new model from a spec, its weights drawn from a seed, as a checkpoint to pretrain"] = "إنشاء نموذج جديد من مواصفة بأوزان مسحوبة من بذرة، كنقطة حفظ للتدريب المسبق",
        ["Write a spec file to make a new model from (idrak create), every setting explained"] = "كتابة ملف مواصفة لإنشاء نموذج جديد منه (idrak create) مع شرح كل إعداد",
        ["Train every weight of a model (one made with idrak create) on token files and records, in stages"] = "تدريب كل أوزان نموذج (أنشئ بالأمر idrak create) على ملفات رموز وسجلات، على مراحل",
        ["Write a pretrain.json (stages, sources and settings) to start a pretraining run from"] = "كتابة ملف pretrain.json (المراحل والمصادر والإعدادات) لبدء تدريب مسبق منه",
        ["Tuning pages drawn from text: each record's answer set as scanned-looking pages"] = "صفحات ضبط مرسومة من النص: نص إجابة كل سجل في صفحات تشبه المسح الضوئي",
        ["Layers, shapes, parameters, FLOPs and memory of a network.json"] = "طبقات ملف network.json وأشكالها ومعاملاتها و FLOPs والذاكرة",
        ["Design a network and its training setup for a data set"] = "تصميم شبكة وإعداد تدريبها لمجموعة بيانات",
        ["Draw a network.json as text, Mermaid or SVG"] = "رسم ملف network.json نصا أو بصيغة Mermaid أو SVG",
        ["Trains a small built-in sample in seconds on the device, with the speed"] = "تدريب مثال صغير مدمج في ثوان على الجهاز، مع السرعة",
        ["Writes the generated GPU kernels (PTX, SPIR-V, GCN) for debugging"] = "كتابة نوى بطاقة الرسومات المولدة (PTX و SPIR-V و GCN) لتصحيح الأخطاء",
        ["Which kernel each operation runs on a device: registered, its own, composed, host fallback or none"] = "النواة التي تشغل كل عملية على جهاز: مسجلة، أو نواة الجهاز، أو مركبة، أو بديل المضيف، أو لا شيء",
        ["Kernels on {0} ({1}): {2}"] = "النوى على {0} ({1}): {2}",
        ["Its kernels are loaded: the operations marked device run on it."] = "نوى الجهاز محملة: العمليات المعلمة بالجهاز تعمل عليه.",
        ["Its kernels are unavailable ({0}): the operations marked device take the host fallback."] = "نوى الجهاز غير متاحة ({0}): العمليات المعلمة بالجهاز تعمل عبر بديل المضيف.",
        ["Operation"] = "العملية",
        ["Kernel"] = "النواة",
        ["Without its own"] = "دون نواة خاصة",
        ["Declared by"] = "عرفتها",
        ["library"] = "المكتبة",
        ["plug-in"] = "إضافة",
        ["registered"] = "مسجلة",
        ["device"] = "الجهاز",
        ["composed"] = "مركبة",
        ["host"] = "المضيف",
        ["none"] = "لا شيء",
        ["Writes a new project: console, webapi, rag or plugin"] = "كتابة مشروع جديد: console أو webapi أو rag أو plugin",
        ["Imports an ONNX model into Idrak layers and saves a model package (.ikm)"] = "استيراد نموذج ONNX إلى طبقات إدراك وحفظ حزمة نموذج (.ikm)",
        ["Exports a model package (.ikm) or a network JSON to ONNX"] = "تصدير حزمة نموذج (.ikm) أو ملف JSON لشبكة إلى ONNX",
        ["Checks an ONNX model: Idrak's import against a round trip and against ONNX Runtime"] = "فحص نموذج ONNX: استيراد إدراك مقابل رحلة ذهاب وعودة ومقابل ONNX Runtime",
        ["An interactive prompt for idrak commands, with history and completion"] = "موجه تفاعلي لأوامر idrak، مع السجل والإكمال",
        ["Runs the library's tests from a source checkout"] = "تشغيل اختبارات المكتبة من نسخة المصدر",
        ["Runs an idrak command with telemetry printed live or written to JSON Lines"] = "تشغيل أمر idrak مع القياسات مطبوعة مباشرة أو مكتوبة بصيغة JSON Lines",
        ["Sizes and paths of the caches (models, tuning, kernels, downloads)"] = "أحجام التخزين المؤقت ومساراته (النماذج والضبط والنوى والتنزيلات)",
        ["Clears one part of the cache (models, tuning, kernels) or all of it"] = "مسح جزء من التخزين المؤقت (النماذج أو الضبط أو النوى) أو كله",
        ["Prints a shell completion script (bash, zsh, fish, pwsh)"] = "طباعة نص الإكمال للصدفة (bash أو zsh أو fish أو pwsh)",
        ["Prints a config value (dotted keys, e.g. aliases.qwen.model)"] = "طباعة قيمة من الإعدادات (مفاتيح بنقاط، مثل aliases.qwen.model)",
        ["Save environment variables for every idrak run, in any terminal (asks for them, with suggested values)"] =
            "حفظ متغيرات البيئة لكل تشغيل للأداة idrak في أي طرفية (يسأل عنها ويقترح قيمها)",
        ["Remove every saved environment variable: all back to their defaults (asks first)"] =
            "إزالة كل متغيرات البيئة المحفوظة لتعود كلها إلى قيمها الافتراضية (يسأل أولا)",
        ["Remove environment variables saved by idrak env set"] = "إزالة متغيرات البيئة التي حفظها idrak env set",
        ["Sets a config value (JSON values such as [\"a.dll\"] or 4 are kept as JSON)"] = "تعيين قيمة في الإعدادات (تحفظ قيم JSON مثل [\"a.dll\"] أو 4 بصيغة JSON)",
        ["Removes a config value"] = "إزالة قيمة من الإعدادات",
        ["Every config value (or a profile's), and the file's path"] = "كل قيم الإعدادات (أو قيم ملف شخصي)، ومسار الملف",
        ["Every device: backend, name, memory, compute units, subgroup size, matrix units, kernel width"] =
            "كل الأجهزة: الواجهة الخلفية والاسم والذاكرة ووحدات الحوسبة وحجم المجموعة الفرعية ووحدات المصفوفات وعرض النوى",
        ["What works on this machine and what to fix: runtime, backends, devices, caches, disk, environment"] =
            "ما يعمل على هذا الجهاز وما يجب إصلاحه: بيئة التشغيل والواجهات الخلفية والأجهزة والتخزين المؤقت والقرص والبيئة",
        ["Every environment variable Idrak reads: value, default and meaning"] = "كل متغيرات البيئة التي تقرؤها إدراك: القيمة والافتراضي والمعنى",
        ["Builds a cluster topology file, asking for each input with a suggestion from this machine"] = "إنشاء ملف بنية العنقود بالسؤال عن كل مدخل مع اقتراح من هذا الجهاز",
        ["Shows a topology file: its ranks, its links and the time an all-reduce would take on it"] = "عرض ملف بنية العنقود: رتبه وروابطه والوقت الذي يستغرقه الجمع الشامل عليه",
        ["Runs training on a simulated cluster: every rank of a topology file in this process"] = "تشغيل التدريب على عنقود محاكى: كل رتب ملف البنية داخل هذه العملية",
        ["Starts this machine's ranks of a cluster: the command once per rank of its node"] = "تشغيل رتب هذا الجهاز من العنقود: الأمر مرة لكل رتبة في عقدته",
        ["Opens the cluster dashboard: set up a topology, start and steer simulated runs, follow real ones"] =
            "فتح لوحة العنقود: إعداد البنية وتشغيل التشغيلات المحاكاة والتحكم بها ومتابعة التشغيلات الحقيقية",
        ["Measures the bandwidth and latency of every pair of ranks of a cluster, cold and warm apart"] =
            "قياس عرض النطاق وزمن الاستجابة لكل زوج من رتب العنقود، الجولة الأولى منفصلة عن الجولات اللاحقة",
        ["Replays a simulated run's fault schedule and clock through a step, and reruns the step"] =
            "إعادة جدول أعطال تشغيل محاكى وساعته حتى خطوة معينة، وإعادة تشغيل تلك الخطوة",
        ["Fits each link's bandwidth and latency to a run's or bench's transfers and keeps the profiles"] =
            "ضبط عرض نطاق كل رابط وزمن استجابته على النقلات المقيسة في تشغيل أو قياس، وحفظهما",
        ["Every registered transport, its capabilities, and whether it is available here and why"] =
            "كل وسائل النقل المسجلة وقدراتها، وهل هي متاحة على هذا الجهاز ولماذا",
        ["Writes the config file: default device, cache folder, model aliases"] = "كتابة ملف الإعدادات: الجهاز الافتراضي ومجلد التخزين المؤقت وأسماء النماذج المختصرة",
        ["Stores a token for the Hugging Face hub, GitHub or Kaggle where the library reads it"] = "حفظ رمز دخول لمستودع Hugging Face أو GitHub أو Kaggle حيث تقرؤه المكتبة",
        ["Removes a stored token (Hugging Face hub, GitHub or Kaggle)"] = "إزالة رمز دخول محفوظ (مستودع Hugging Face أو GitHub أو Kaggle)",
        ["Everything registered: formats, families, RoPE scalings, tool-call formats, ops, devices"] =
            "كل ما هو مسجل: الصيغ والعائلات وتحجيمات RoPE وصيغ استدعاء الأدوات والعمليات والأجهزة",
        ["What the plug-ins override: each registry entry, where it comes from and its failure policy"] =
            "ما تستبدله الإضافات: كل مدخل في السجلات ومصدره وسياسة التعامل مع إخفاقه",
        ["Every registered weight, KV cache, checkpoint, dataset and tool-call format"] = "كل الصيغ المسجلة: الأوزان وذاكرة KV ونقاط الحفظ ومجموعات البيانات واستدعاء الأدوات",
        ["A report (Markdown and JSON) of the machine, devices, drivers, tests and benchmarks"] = "تقرير (Markdown و JSON) عن الجهاز والأجهزة والمشغلات والاختبارات وقياسات الأداء",
        ["The Android (Termux) setup steps that are safe to automate, then the phone checks"] = "خطوات إعداد Android (في Termux) الآمنة للأتمتة، ثم فحوص الهاتف",
        ["Whether a newer version of the tool exists, and the command to install it"] = "هل يوجد إصدار أحدث من الأداة، والأمر الذي يثبته",
        ["Speed of a model (tokens per second, GFLOP/s, memory) or of the kernels on a device"] = "سرعة نموذج (رموز في الثانية و GFLOP/s والذاكرة) أو سرعة النوى على جهاز",
        ["Speed and memory of reading, drawing, writing, editing and signing documents, cold and warm"] = "سرعة قراءة المستندات ورسمها وكتابتها وتحريرها وتوقيعها وذاكرتها، في أول تشغيل وبعد الإحماء",
        ["Compare token ids, chat templates, logits and greedy output with a transformers reference"] =
            "مقارنة أرقام الرموز وقوالب المحادثة والقيم اللوغاريتمية والمخرجات الجشعة بمرجع transformers",
        ["Compares a vision-language model with a transformers reference: pixels, features, logits, tokens"] =
            "مقارنة نموذج رؤية ولغة بمرجع transformers: البكسلات والخصائص والقيم اللوغاريتمية والرموز",
        ["Answer metrics of a chat model on held-out conversations (accuracy, exact match, F1, error rates)"] = "مقاييس إجابات نموذج محادثة على محادثات محجوزة (الدقة والتطابق التام و F1 ومعدلات الخطأ)",
        ["Perplexity of a text under a model (compare weight formats and fine-tunes)"] = "حيرة نص تحت نموذج (لمقارنة صيغ الأوزان والضبط الدقيق)",
        ["Time per layer, operation and kernel of one decoding step"] = "الوقت لكل طبقة وعملية ونواة في خطوة فك ترميز واحدة",
        ["The kernel choices measured on this machine (the tuning caches); --reset clears them"] = "اختيارات النوى المقيسة على هذا الجهاز (مخازن الضبط)؛ والخيار --reset يمسحها",
        ["Give a model (and its weight and KV formats) a short name, kept in the config"] = "إعطاء نموذج (وصيغ أوزانه وذاكرة KV) اسما مختصرا يحفظ في الإعدادات",
        ["The model aliases in the config"] = "أسماء النماذج المختصرة في الإعدادات",
        ["Remove a model alias from the config"] = "إزالة اسم مختصر لنموذج من الإعدادات",
        ["Convert between GGUF and Hugging Face folders (safetensors bf16, f16, f32)"] = "التحويل بين GGUF ومجلدات Hugging Face (ملفات safetensors بصيغة bf16 أو f16 أو f32)",
        ["Which tensors differ between two checkpoints, and by how much"] = "الموترات المختلفة بين نقطتي حفظ، ومقدار الاختلاف",
        ["Supported model families and what each supports (windows, soft-capping, RoPE scalings, experts, GGUF)"] =
            "عائلات النماذج المدعومة وما تدعمه كل منها (النوافذ والتحديد الناعم وتحجيمات RoPE والخبراء و GGUF)",
        ["Tensor names, shapes, types and metadata of a GGUF, safetensors or .ikm file"] = "أسماء الموترات وأشكالها وأنواعها وبياناتها الوصفية في ملف GGUF أو safetensors أو .ikm",
        ["Cached models with sizes, formats and last use"] = "النماذج المخزنة مع أحجامها وصيغها وآخر استخدام",
        ["Memory per weight and KV format at a context length, against each device's memory"] = "الذاكرة لكل صيغة أوزان وذاكرة KV عند طول سياق، مقابل ذاكرة كل جهاز",
        ["Merge a LoRA or DoRA adapter into the base weights"] = "دمج محول LoRA أو DoRA في الأوزان الأساسية",
        ["Download a Hugging Face model or a GGUF file into the cache, with progress and resume"] = "تنزيل نموذج من Hugging Face أو ملف GGUF إلى التخزين المؤقت، مع التقدم والاستئناف",
        ["Pack a model's weights (int8, int4, bf16 or any registered format): size and a quick perplexity check"] =
            "ضغط أوزان نموذج (int8 أو int4 أو bf16 أو أي صيغة مسجلة): الحجم وفحص سريع للحيرة",
        ["Remove a cached model"] = "إزالة نموذج مخزن",
        ["Search the Hugging Face hub for models Idrak can load"] = "البحث في مستودع Hugging Face عن نماذج تستطيع إدراك تحميلها",
        ["Family, parameters, layers, context, vocabulary, RoPE, windows, chat template, files and license of a model"] =
            "عائلة النموذج ومعاملاته وطبقاته وسياقه ومفرداته و RoPE ونوافذه وقالب محادثته وملفاته وترخيصه",
        ["Check a cached model's files: sizes, hashes where the hub gives them, readable tensors"] =
            "فحص ملفات نموذج مخزن: الأحجام، والبصمات حيث يعطيها المستودع، وقابلية قراءة الموترات",
        ["Answer a question from an index's passages with a chat model, citing them"] = "الإجابة عن سؤال من مقاطع فهرس بنموذج محادثة، مع الإشارة إليها",
        ["Retrieval quality of an index (hit rate, MRR) on question/passage pairs"] = "جودة الاسترجاع لفهرس (معدل الإصابة و MRR) على أزواج سؤال ومقطع",
        ["Chunk a folder's text files and build a search index (BM25, and vectors with --model)"] = "تقطيع ملفات نصية في مجلد وبناء فهرس بحث (BM25، ومتجهات مع --model)",
        ["The best passages of an index for a query, with scores (no generation)"] = "أفضل مقاطع فهرس لاستعلام، مع الدرجات (بلا توليد)",
        ["The coding agent: reads, searches, edits files and runs commands in a folder"] = "وكيل البرمجة: يقرأ الملفات ويبحث فيها ويحررها وينفذ الأوامر في مجلد",
        ["> the model is told: {0}"] = "> يقال للنموذج: {0}",
        ["Files changed: {0}"] = "الملفات التي تغيرت: {0}",
        ["Stopped after {0} replies: the task may not be done (--rounds allows more)."] = "توقف بعد {0} من الردود: قد لا تكون المهمة قد أنجزت (الخيار --rounds يسمح بالمزيد).",
        ["Stopped at the time limit: the task may not be done (--time-limit allows more)."] = "توقف عند حد الوقت: قد لا تكون المهمة قد أنجزت (الخيار --time-limit يسمح بالمزيد).",
        ["Stopped: the model's replies were cut at their length limit before they were complete (--max-tokens or --context allows more)."] =
            "توقف: قطعت ردود النموذج عند حد طولها قبل أن تكتمل (الخيار --max-tokens أو --context يسمح بالمزيد).",
        ["Stopped: the model went round in circles, making the same calls again with the same results (--repeat-rounds)."] =
            "توقف: ظل النموذج يدور في حلقة ويعيد الاستدعاءات نفسها بالنتائج نفسها (الخيار --repeat-rounds).",
        ["Stopped: the model's last reply was empty."] = "توقف: كان الرد الأخير من النموذج فارغا.",
        ["The model answered, but no file was changed."] = "أجاب النموذج، لكن لم يتغير أي ملف.",
        ["Not done: {0} of {1}: {2}"] = "لم ينجز: {0} للملف {1}: {2}",
        ["The conversation did not fit the context window in {0} replies, so its start was not read: give a larger one with --context."] =
            "لم تتسع نافذة السياق للمحادثة في {0} من الردود، فلم تقرأ بدايتها: أعط نافذة أكبر بالخيار --context.",
        ["Answers many prompts (JSON Lines) with batched generation, resumable"] = "الإجابة عن موجهات كثيرة (JSON Lines) بتوليد على دفعات، مع إمكانية الاستئناف",
        ["Interactive chat with a model, streamed with tokens per second"] = "محادثة تفاعلية مع نموذج، تبث مع عدد الرموز في الثانية",
        ["The same prompt on two models (or two settings of one), answers side by side with speed"] = "الموجه نفسه على نموذجين (أو إعدادين لنموذج)، والإجابات جنبا إلى جنب مع السرعة",
        ["Embeddings of lines or files to JSON or .npy"] = "تضمينات السطور أو الملفات إلى JSON أو .npy",
        ["One answer to a prompt (argument, --input file or piped), then exit"] = "إجابة واحدة عن موجه (وسيط أو ملف --input أو مدخل منقول)، ثم الخروج",
        ["Tokens, ids, offsets and type ids of text (--chat renders the chat template first, --count only counts)"] =
            "رموز نص وأرقامها ومواضعها وأنواعها (الخيار --chat يطبق قالب المحادثة أولا، و --count يعد فقط)",
        ["The chat template, its tool-call format and a rendered sample conversation with a tool call"] = "قالب المحادثة وصيغة استدعاء الأدوات فيه ومحادثة مثال مع استدعاء أداة",
        ["Raw completion of a text, without the chat template"] = "إكمال خام لنص، دون قالب المحادثة",
        ["The tools an assembly registers: names, descriptions and parameters"] = "الأدوات التي تسجلها مكتبة: الأسماء والأوصاف والمعاملات",
        ["Calls each tool of an assembly with sample arguments and shows the results"] = "استدعاء كل أداة في مكتبة بوسائط مثال وعرض النتائج",
        ["Serve the tools of an assembly over MCP (standard input/output, or http)"] = "تقديم أدوات مكتبة عبر MCP (المدخل والمخرج القياسيان، أو http)",
        ["Check a running server (Idrak or any compatible one): reachable, APIs, models, latency"] = "فحص خادم يعمل (إدراك أو أي خادم متوافق): الوصول والواجهات والنماذج وزمن الاستجابة",
        ["Models of a running server: loaded or not, memory, context, last use"] = "نماذج خادم يعمل: محملة أو لا، والذاكرة والسياق وآخر استخدام",
        ["Stop a running server; open requests finish first"] = "إيقاف خادم يعمل؛ وتنتهي الطلبات المفتوحة أولا",
        ["Load a model in a running server now, instead of on its first request"] = "تحميل نموذج في خادم يعمل الآن، بدلا من تحميله عند أول طلب",
        ["Unload a model from a running server, freeing its memory"] = "إلغاء تحميل نموذج من خادم يعمل، وتحرير ذاكرته",
        ["Call an endpoint of a running server (for scripts and checks)"] = "استدعاء نقطة نهاية في خادم يعمل (للنصوص البرمجية والفحوص)",
        ["Make an API key for serve (printed once; the config keeps only its hash)"] = "إنشاء مفتاح API للأمر serve (يطبع مرة واحدة؛ وتحفظ الإعدادات بصمته فقط)",
        ["The API keys serve accepts (names and dates; the keys are not stored)"] = "مفاتيح API التي يقبلها serve (الأسماء والتواريخ؛ والمفاتيح لا تحفظ)",
        ["Remove an API key (servers started afterwards no longer accept it)"] = "إزالة مفتاح API (الخوادم التي تبدأ بعد ذلك لا تقبله)",
        ["Serve models over the chat API and the OpenAI-style API on one port"] = "تقديم النماذج عبر واجهة المحادثة والواجهة بأسلوب OpenAI على منفذ واحد",
        ["Serve models and open a small web chat page in the browser"] = "تقديم النماذج وفتح صفحة محادثة صغيرة في المتصفح",
        ["Train a builder JSON network, or fine-tune an image model, on a CSV, image folders or annotated images"] =
            "تدريب شبكة من ملف JSON للبناء، أو ضبط نموذج صور ضبطا دقيقا، على ملف CSV أو مجلدات صور أو صور موسومة",
        ["{0} Load its plug-in with -P (--plugin)."] = "{0} حمل الإضافة التي تسجله بالخيار -P (--plugin).",
        ["Continue a training run from its last checkpoint (the remaining epochs, or --epochs N more)"] =
            "متابعة تدريب من آخر نقطة حفظ (الحقب المتبقية، أو --epochs N إضافية)",
        ["Training runs (from their JSON Lines logs): epochs, best epoch and loss, time, status"] = "عمليات التدريب (من سجلاتها بصيغة JSON Lines): الحقب وأفضل حقبة والخسارة والوقت والحالة",
        ["One training run: settings, loss curves, epochs, best epoch, time, a cluster run's network share"] =
            "عملية تدريب واحدة: الإعدادات ومنحنيات الخسارة والحقب وأفضل حقبة والوقت وحصة الشبكة في تشغيل العنقود",
        ["Training runs side by side: settings, best epoch and loss, time, and their validation curves"] =
            "عمليات تدريب جنبا إلى جنب: الإعدادات وأفضل حقبة والخسارة والوقت ومنحنيات التحقق",
        ["Run a model package (.ikm) or an image model on new rows or images: classes, boxes, masks or features"] =
            "تشغيل حزمة نموذج (.ikm) أو نموذج صور على صفوف أو صور جديدة: أصناف أو مربعات أو أقنعة أو سمات",
        ["Bundle a network, its weights, scalers and tokenizer from a folder into one model package (.ikm)"] =
            "جمع شبكة وأوزانها ومقاييسها ومقطع رموزها من مجلد في حزمة نموذج واحدة (.ikm)",
        ["Distil a teacher model into a student: its token probabilities (on the fly or precomputed) or its answers"] =
            "تقطير نموذج معلم في نموذج طالب: احتمالات رموزه (أثناء التدريب أو محسوبة مسبقا) أو إجاباته",
        ["Reinforcement learning of a model's adapters: GRPO, PPO, on-policy distillation, DPO, ORPO, SimPO"] =
            "التعلم المعزز لمحولات نموذج: GRPO و PPO والتقطير على إجابات النموذج نفسه و DPO و ORPO و SimPO",
        ["Fine-tune language models (LoRA, QLoRA, DoRA, DPO/ORPO/SimPO); evaluate, chat, export, download, info"] =
            "الضبط الدقيق لنماذج اللغة (LoRA و QLoRA و DoRA و DPO/ORPO/SimPO)؛ والتقييم والمحادثة والتصدير والتنزيل والمعلومات",
        ["Write a commented tune.json (model, data, adapter and training settings) for idrak tune --config"] =
            "كتابة ملف tune.json بتعليقات (النموذج والبيانات والمحول وإعدادات التدريب) للأمر idrak tune --config",
        ["Versions of the tool, the libraries, the .NET runtime and the device drivers"] = "إصدارات الأداة والمكتبات وبيئة .NET ومشغلات الأجهزة",

        // idrak bench: the kernel benchmarks' warm-up, cold and warm values.
        ["kernels on {0} ({1}): {2}; the median of {3} timed calls each"] = "النوى على {0} ({1}): {2}؛ القيمة وسيط {3} استدعاءات مقيسة لكل قياس",
        [", small shapes"] = "، بأشكال صغيرة",
        ["  warm-up: until {0} rounds of at least {1} agree within {2:0.##}% and nothing is compiled, at most {3} or {4} calls; Cold: the first call"] =
            "  الإحماء: حتى تتفق {0} جولات مدة كل منها {1} على الأقل في حدود {2:0.##}% ولا يترجم شيء، بحد أقصى {3} أو {4} استدعاء؛ Cold: الاستدعاء الأول",
        ["    {0} {1} warm, {2} cold{3}; settled after {4} warm-up calls"] = "    دافئ {0} {1}، بارد {2}{3}؛ استقر بعد {4} استدعاء إحماء",
        ["    {0} {1} warm, {2} cold{3}; not settled after {4} warm-up calls (the budget ran out)"] =
            "    دافئ {0} {1}، بارد {2}{3}؛ لم يستقر بعد {4} استدعاء إحماء (نفدت المدة المتاحة)",
        [" ({0} ms of it compiling {1} methods)"] = " ({0} ms منها في ترجمة {1} دالة)",
        ["  {0} of {1} measurements did not settle within the warm-up budget (a busy machine?); raise --warmup or --settle"] =
            "  لم يستقر {0} من {1} قياسات ضمن مدة الإحماء المتاحة (جهاز مشغول؟)؛ ارفع --warmup أو --settle",
        ["  '{0}' was timed another way ({1}, now {2}): a change includes the method's"] =
            "  قيست '{0}' بطريقة أخرى ({1}، والآن {2}): التغير يشمل أثر الطريقة",
        ["{0}'s kernels are unavailable: {1}; every operation runs on the host, so these numbers are the CPU's, not {0}'s"] =
            "نوى {0} غير متاحة: {1}؛ كل عملية تعمل على المضيف، فهذه الأرقام أرقام المعالج لا أرقام {0}",
        ["{0}: {1} operation calls ran on the host while it was measured, their operands copied to the CPU and back: {2}"] =
            "{0}: عمل {1} من استدعاءات العمليات على المضيف أثناء القياس، ونسخت معطياتها إلى المعالج ثم أعيدت: {2}",
        ["on the host: {0}"] = "على المضيف: {0}",
        ["{0} (on the host)"] = "{0} (على المضيف)",
        ["  '{0}' was measured while {1}'s kernels were unavailable ({2}): its numbers there are the CPU's"] =
            "  قيست '{0}' ونوى {1} غير متاحة ({2}): أرقامها هناك أرقام المعالج",
    };
}
