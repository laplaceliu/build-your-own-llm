import { defineConfig } from 'vitepress'
import { withMermaid } from 'vitepress-plugin-mermaid'

export default withMermaid(
  defineConfig({
    lang: 'zh-CN',
    title: '从零构建大语言模型',
    description: '基于 C++ & LibTorch 的大语言模型全栈实战教程：从张量、Bigram、BPE、Attention、GPT-2 预训练、微调、LoRA 到 HTTP 服务、Agent 与 GRPO 推理模型',
    base: '/build-your-own-llm/',
    lastUpdated: true,
    cleanUrls: true,

    head: [
      ['link', { rel: 'icon', type: 'image/svg+xml', href: '/build-your-own-llm/logo.svg' }],
      ['meta', { name: 'theme-color', content: '#4f46e5' }]
    ],

    markdown: {
      math: true,
      lineNumbers: true
    },

    mermaid: {
      theme: 'neutral'
    },

    mermaidPlugin: {
      class: 'mermaid my-mermaid'
    },

    themeConfig: {
      logo: '/logo.svg',
      siteTitle: '从零构建 LLM (C++ & LibTorch)',

      nav: [
        { text: '首页', link: '/' },
        { text: '教程导览', link: '/guide/overview' },
        { text: '环境准备', link: '/guide/prerequisites' },
        {
          text: '快速跳转',
          items: [
            { text: '第一部分：基石与 GPT 架构 (Ch 0–4)', link: '/chapters/ch00-hello-torch' },
            { text: '第二部分：预训练与微调实战 (Ch 5–9)', link: '/chapters/ch05-pretraining' },
            { text: '第三部分：服务化、Agent 与推理模型 (Ch 10–13)', link: '/chapters/ch10-serving' }
          ]
        },
        {
          text: 'GitHub',
          link: 'https://github.com/laplaceliu/build-your-own-llm'
        }
      ],

      sidebar: [
        {
          text: '起步与导览',
          collapsed: false,
          items: [
            { text: '教程导览与全景路线', link: '/guide/overview' },
            { text: '环境准备与快速上手', link: '/guide/prerequisites' }
          ]
        },
        {
          text: '第一部分：基石与 GPT 架构',
          collapsed: false,
          items: [
            { text: '第 0 章：Hello LibTorch 张量与自动微分', link: '/chapters/ch00-hello-torch' },
            { text: '第 1 章：从 Bigram 开始理解语言模型', link: '/chapters/ch01-bigram' },
            { text: '第 2 章：文本数据、BPE 分词与嵌入', link: '/chapters/ch02-text-data' },
            { text: '第 3 章：编码注意力机制', link: '/chapters/ch03-attention' },
            { text: '第 4 章：从头实现 GPT 模型', link: '/chapters/ch04-gpt' }
          ]
        },
        {
          text: '第二部分：预训练与微调实战',
          collapsed: false,
          items: [
            { text: '第 5 章：在无标签数据上预训练', link: '/chapters/ch05-pretraining' },
            { text: '第 6 章：分类微调（SMS 垃圾短信）', link: '/chapters/ch06-finetuning' },
            { text: '第 7 章：指令微调与 Ollama 评估', link: '/chapters/ch07-instruction-tuning' },
            { text: '第 8 章：训练工程化（Warmup / 衰减 / 裁剪）', link: '/chapters/ch08-training-loop' },
            { text: '第 9 章：LoRA 参数高效微调', link: '/chapters/ch09-lora' }
          ]
        },
        {
          text: '第三部分：服务化、Agent 与推理模型',
          collapsed: false,
          items: [
            { text: '第 10 章：训练-推理分离与 HTTP 服务', link: '/chapters/ch10-serving' },
            { text: '第 11 章：NL → Bash 专项微调', link: '/chapters/ch11-nl2bash' },
            { text: '第 12 章：Function Calling Agent', link: '/chapters/ch12-toolcalling' },
            { text: '第 13 章：推理模型实战（CoT / SFT / GRPO）', link: '/chapters/ch13-reasoning' }
          ]
        }
      ],

      socialLinks: [
        { icon: 'github', link: 'https://github.com/laplaceliu/build-your-own-llm' }
      ],

      editLink: {
        pattern: 'https://github.com/laplaceliu/build-your-own-llm/edit/main/docs/:path',
        text: '在 GitHub 上编辑此页'
      },

      footer: {
        message: '基于 C++17 & LibTorch 打造的开源大语言模型实战教程',
        copyright: 'Copyright © 2026 laplaceliu'
      },

      outline: {
        level: [2, 3],
        label: '本页目录'
      },

      docFooter: {
        prev: '上一章',
        next: '下一章'
      },

      lastUpdated: {
        text: '最后更新于'
      },

      darkModeSwitchLabel: '外观',
      lightModeSwitchTitle: '切换到浅色模式',
      darkModeSwitchTitle: '切换到深色模式',
      sidebarMenuLabel: '目录',
      returnToTopLabel: '回到顶部',

      search: {
        provider: 'local',
        options: {
          translations: {
            button: {
              buttonText: '搜索教程',
              buttonAriaLabel: '搜索教程'
            },
            modal: {
              noResultsText: '无法找到相关内容',
              resetButtonTitle: '清除查询条件',
              footer: {
                selectText: '选择',
                navigateText: '切换',
                closeText: '关闭'
              }
            }
          }
        }
      }
    }
  })
)
