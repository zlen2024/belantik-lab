# Review queue

One file per review. An agent that needs a review writes the file; any reviewer agent picks it up when it is free.

**Asking for a review**

1. Copy `TEMPLATE.md` to `YYYY-MM-DD_<topic>.md`.
2. List every file to read, and write a prompt that a reviewer with no earlier context can follow.
3. Leave `reviewer: any`, or name one if the user asked for it. Set `status: open`.

**Reviewing**

1. Pick a file with `status: open` whose `reviewer` is `any` or you.
2. Set `status: in_review`, and fill `reviewed_by` and `model`.
3. Read all listed files. Write only in the **Review** section. Do not change the reviewed files.
4. Set `status: done` and `completed`.

**After a review:** the author answers each finding under **Response**, then sets `status: closed`. A review is advice; the user decides any change of direction.

List open reviews from the workspace root:

```bash
grep -l "^status: open" shared/reviews/*.md | grep -v TEMPLATE
```
