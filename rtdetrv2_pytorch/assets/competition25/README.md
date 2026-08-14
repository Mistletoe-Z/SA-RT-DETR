# Competition-25 RemoteCLIP assets

Place the two user-generated files here before checkpoint conversion or
training:

- `remoteclip_prototypes_comp25_tensor.pth`
- `remoteclip_prompts_comp25.json`

Both files are deliberately absent until the final 25-class RemoteCLIP assets
are supplied. The converter validates their shape, class ids, class order, and
names against `configs/competition/sa_competition25.yml`.
